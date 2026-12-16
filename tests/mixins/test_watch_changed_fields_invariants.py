"""Invariants for public watch-stream ``changed_fields`` projection."""

from datetime import datetime, timezone
import importlib
import json
import pkgutil
import sys
import types
from typing import ClassVar, Dict, List, Optional, Set, Tuple, Type

from pydantic import (
    BaseModel,
    Field,
    SecretBytes,
    SecretStr,
    field_serializer,
    model_serializer,
)
import pytest

import gpustack.schemas as schemas_pkg
from gpustack.mixins.active_record import (
    ActiveRecordMixin,
    _contains_restricted_watch_type,
    _public_serializer_redactions,
    _unwrap_optional,
)
from gpustack.schemas.cache_services import CacheService, CacheServiceConfig
from gpustack.schemas.clusters import (
    CloudCredential,
    Cluster,
    ClusterProvider,
    ImageCredential,
    K8sOptions,
)
from gpustack.schemas.config import PredefinedConfigNoDefaults
from gpustack.schemas.gpu_instance_persistent_volume_types import (
    GPUInstancePersistentVolumeS3,
    GPUInstancePersistentVolumeType,
    GPUInstancePersistentVolumeTypePublic,
    GPUInstancePersistentVolumeTypeSpec,
)
from gpustack.schemas.model_provider import (
    ModelProvider,
    ModelProviderTypeEnum,
    OpenAIConfig,
)
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.bus import Event, EventType
from gpustack.server.coordinator.base import encode_watch_event

# Auditable allowlist of models opting into synthetic changed_fields keys
# outside their sibling Public schema.
WATCH_EXTRA_CHANGED_FIELDS_ALLOWLIST: Dict[str, Tuple[str, ...]] = {
    "ModelRouteTarget": ("model",),
}


def _discover_table_models() -> List[Type[ActiveRecordMixin]]:
    for _, modname, _ in pkgutil.iter_modules(schemas_pkg.__path__):
        importlib.import_module(f"gpustack.schemas.{modname}")

    discovered: Set[Type[ActiveRecordMixin]] = set()
    stack: List[Type[ActiveRecordMixin]] = list(ActiveRecordMixin.__subclasses__())
    while stack:
        cls = stack.pop()
        discovered.add(cls)
        stack.extend(cls.__subclasses__())

    return sorted(
        (
            cls
            for cls in discovered
            if hasattr(cls, "model_fields") and getattr(cls, "__tablename__", None)
        ),
        key=lambda cls: cls.__name__,
    )


def _restricted_fields_for_model(cls: Type[ActiveRecordMixin]) -> Set[str]:
    """Identify every model column that must never pass raw history to watch clients."""
    orm_fields = set(cls.model_fields.keys())
    public_class = cls._public_class()
    if public_class is None:
        return orm_fields

    redact_all, serializer_redacted = _public_serializer_redactions(public_class)
    if redact_all:
        return orm_fields

    restricted: Set[str] = set(cls.__watch_redacted_fields__)
    pub_fields = public_class.model_fields
    for name in orm_fields:
        pub_field = pub_fields.get(name)
        if pub_field is None or getattr(pub_field, "exclude", False):
            restricted.add(name)
            continue
        if name in serializer_redacted:
            restricted.add(name)
            continue
        pub_ann = getattr(pub_field, "annotation", None)
        orm_ann = getattr(cls.model_fields[name], "annotation", None)
        if _contains_restricted_watch_type(pub_ann) or _contains_restricted_watch_type(
            orm_ann
        ):
            restricted.add(name)
            continue
        if _unwrap_optional(orm_ann) != _unwrap_optional(pub_ann):
            restricted.add(name)
    return restricted


def test_all_table_models_drop_non_public_and_restricted_watch_changed_fields():
    table_models = _discover_table_models()
    assert table_models

    for cls in table_models:
        restricted = _restricted_fields_for_model(cls)
        public_class = cls._public_class()
        raw_changes = {
            field: (f"canary-old-{field}", f"canary-new-{field}")
            for field in sorted(restricted)
        }
        raw_changes["__nonexistent_internal_col__"] = (
            "canary-old-unknown",
            "canary-new-unknown",
        )
        if public_class is not None and "id" in cls._watch_changed_fields_allowlist():
            raw_changes["id"] = (1, 2)

        snapshot = dict(raw_changes)
        projected = cls._project_watch_changed_fields(raw_changes)

        # Bus event changed_fields must never be mutated in place.
        assert raw_changes == snapshot

        frame = encode_watch_event(
            Event(type=EventType.UPDATED, data={"id": 1}, changed_fields=projected)
        )
        assert "canary-" not in frame, (
            f"{cls.__name__} leaked restricted changed_fields into watch frame: "
            f"{sorted(set(projected) & set(raw_changes))}"
        )
        if public_class is None:
            assert projected == {}
        elif "id" in cls._watch_changed_fields_allowlist():
            assert projected == {"id": (1, 2)}


def test_watch_extra_changed_fields_opt_ins_are_explicitly_allowlisted():
    actual = {
        cls.__name__: cls.__watch_extra_changed_fields__
        for cls in _discover_table_models()
        if cls.__watch_extra_changed_fields__
    }
    assert actual == WATCH_EXTRA_CHANGED_FIELDS_ALLOWLIST, (
        "Unexpected or stale __watch_extra_changed_fields__ declarations: "
        f"actual={actual}, expected={WATCH_EXTRA_CHANGED_FIELDS_ALLOWLIST}"
    )


@pytest.mark.asyncio
async def test_cloud_credential_stream_drops_secret_changed_fields(monkeypatch):
    now = datetime.now(timezone.utc)
    cred = CloudCredential(
        id=1,
        name="aws-prod",
        provider=ClusterProvider.DigitalOcean,
        key="AKIA-PUBLIC",
        secret="canary-cloud-secret-current",
        owner_principal_id=1,
        created_at=now,
        updated_at=now,
    )
    history = {
        "secret": ("canary-cloud-secret-old", "canary-cloud-secret-current"),
        "name": ("aws-old", "aws-prod"),
    }

    async def subscribe(**kwargs):
        yield Event(type=EventType.UPDATED, data=cred, changed_fields=history)

    monkeypatch.setattr(CloudCredential, "subscribe", subscribe)
    frames = [json.loads(raw) async for raw in CloudCredential.streaming()]

    assert len(frames) == 1
    assert "canary-cloud-secret" not in json.dumps(frames[0])
    assert "secret" not in frames[0]["data"]
    assert frames[0]["changed_fields"] == {"name": ["aws-old", "aws-prod"]}
    assert "secret" in history


@pytest.mark.asyncio
async def test_model_provider_stream_drops_plaintext_api_tokens(monkeypatch):
    now = datetime.now(timezone.utc)
    provider = ModelProvider(
        id=2,
        name="openai-prod",
        owner_principal_id=1,
        config=OpenAIConfig(type=ModelProviderTypeEnum.OPENAI),
        api_tokens=["canary-sk-live-new"],
        created_at=now,
        updated_at=now,
    )
    history = {
        "api_tokens": (["canary-sk-live-old"], ["canary-sk-live-new"]),
        "name": ("openai-old", "openai-prod"),
    }

    async def subscribe(**kwargs):
        yield Event(type=EventType.UPDATED, data=provider, changed_fields=history)

    monkeypatch.setattr(ModelProvider, "subscribe", subscribe)
    frames = [json.loads(raw) async for raw in ModelProvider.streaming()]

    assert len(frames) == 1
    serialized = json.dumps(frames[0])
    assert "canary-sk-live" not in serialized
    assert len(frames[0]["data"]["api_tokens"]) == 1
    assert frames[0]["data"]["api_tokens"][0]["input"] is None
    assert frames[0]["data"]["api_tokens"][0]["hash"]
    assert frames[0]["changed_fields"] == {"name": ["openai-old", "openai-prod"]}
    assert "api_tokens" in history


@pytest.mark.asyncio
async def test_worker_stream_drops_token_and_excluded_changed_fields(monkeypatch):
    now = datetime.now(timezone.utc)
    worker = Worker(
        id=3,
        name="worker-1",
        cluster_id=1,
        owner_principal_id=1,
        hostname="host-1",
        ip="10.0.0.1",
        ifname="eth0",
        port=10150,
        worker_uuid="canary-worker-uuid",
        machine_id="canary-machine-id",
        token="canary-worker-token-new",
        state=WorkerStateEnum.READY,
        created_at=now,
        updated_at=now,
    )
    history = {
        "token": ("canary-worker-token-old", "canary-worker-token-new"),
        "machine_id": ("canary-machine-old", "canary-machine-id"),
        "worker_uuid": ("canary-uuid-old", "canary-worker-uuid"),
        "gpu_device_configs": ({"0": {"labels": {}}}, {"0": {"labels": {"a": "b"}}}),
        "state": (WorkerStateEnum.NOT_READY, WorkerStateEnum.READY),
    }

    async def subscribe(**kwargs):
        yield Event(type=EventType.UPDATED, data=worker, changed_fields=history)

    monkeypatch.setattr(Worker, "subscribe", subscribe)
    frames = [json.loads(raw) async for raw in Worker.streaming()]

    assert len(frames) == 1
    serialized = json.dumps(frames[0])
    assert "canary-" not in serialized
    assert frames[0]["changed_fields"] == {
        "state": [WorkerStateEnum.NOT_READY.value, WorkerStateEnum.READY.value]
    }


@pytest.mark.asyncio
async def test_pv_type_cluster_and_cache_service_drop_nested_secrets_without_route_hooks(
    monkeypatch,
):
    now = datetime.now(timezone.utc)

    pv_type = GPUInstancePersistentVolumeType(
        id=4,
        name="s3-fast",
        cluster_id=1,
        owner_principal_id=1,
        spec=GPUInstancePersistentVolumeTypeSpec(
            s3=GPUInstancePersistentVolumeS3(
                endpoint="https://s3.example.com",
                access_key="AKIA-TEST",
                secret_key="canary-s3-secret-new",
            )
        ),
        created_at=now,
        updated_at=now,
    )

    pv_projected = GPUInstancePersistentVolumeType._project_watch_changed_fields(
        {
            "spec": (
                {"s3": {"secret_key": "canary-s3-secret-old"}},
                {"s3": {"secret_key": "canary-s3-secret-new"}},
            ),
            "name": ("s3-old", "s3-fast"),
        }
    )
    pv_frame = json.loads(
        encode_watch_event(
            Event(
                type=EventType.UPDATED,
                data=GPUInstancePersistentVolumeTypePublic.model_validate(
                    pv_type.model_dump()
                ),
                changed_fields=pv_projected,
            )
        )
    )
    assert "canary-s3-secret" not in json.dumps(pv_frame)
    assert pv_frame["changed_fields"] == {"name": ["s3-old", "s3-fast"]}

    cluster = Cluster(
        id=5,
        name="prod-cluster",
        provider=ClusterProvider.Kubernetes,
        owner_principal_id=1,
        registration_token="canary-reg-token-new",
        hashed_suffix="canary-suffix",
        worker_config=PredefinedConfigNoDefaults(
            huggingface_token="canary-hf-token-new"
        ),
        k8s_options=K8sOptions(
            imageCredentials=[
                ImageCredential(
                    registry="reg.example",
                    username="u",
                    password="canary-registry-pass-new",
                )
            ]
        ),
        created_at=now,
        updated_at=now,
    )

    async def subscribe_cluster(**kwargs):
        yield Event(
            type=EventType.UPDATED,
            data=cluster,
            changed_fields={
                "registration_token": (
                    "canary-reg-token-old",
                    "canary-reg-token-new",
                ),
                "hashed_suffix": ("canary-suffix-old", "canary-suffix"),
                "worker_config": (
                    {"huggingface_token": "canary-hf-token-old"},
                    {"huggingface_token": "canary-hf-token-new"},
                ),
                "k8s_options": (
                    {"imageCredentials": [{"password": "canary-registry-pass-old"}]},
                    {"imageCredentials": [{"password": "canary-registry-pass-new"}]},
                ),
                "name": ("old-cluster", "prod-cluster"),
            },
        )

    monkeypatch.setattr(Cluster, "subscribe", subscribe_cluster)
    (cluster_frame,) = [json.loads(raw) async for raw in Cluster.streaming()]
    assert "canary-" not in json.dumps(cluster_frame)
    assert cluster_frame["changed_fields"] == {"name": ["old-cluster", "prod-cluster"]}

    cache_service = CacheService(
        id=6,
        name="cache-1",
        cluster_id=1,
        owner_principal_id=1,
        provider_name="lmcache",
        config=CacheServiceConfig(fields={"password": "canary-cache-pass-new"}),
        created_at=now,
        updated_at=now,
    )

    async def subscribe_cache(**kwargs):
        yield Event(
            type=EventType.UPDATED,
            data=cache_service,
            changed_fields={
                "config": (
                    {"fields": {"password": "canary-cache-pass-old"}},
                    {"fields": {"password": "canary-cache-pass-new"}},
                ),
                "name": ("cache-old", "cache-1"),
            },
        )

    monkeypatch.setattr(CacheService, "subscribe", subscribe_cache)
    (cache_frame,) = [json.loads(raw) async for raw in CacheService.streaming()]
    assert "canary-cache-pass" not in json.dumps(cache_frame["changed_fields"])
    assert cache_frame["changed_fields"] == {"name": ["cache-old", "cache-1"]}


def test_watch_projection_handles_synthetic_secret_and_serializer_patterns(monkeypatch):
    mod_name = "_synthetic_watch_projection_models"
    mod = types.ModuleType(mod_name)
    monkeypatch.setitem(sys.modules, mod_name, mod)

    class NestedSecret(BaseModel):
        token: Optional[SecretStr] = None

    class NestedExcluded(BaseModel):
        hidden: Optional[str] = Field(default=None, exclude=True)

    class NestedSerialized(BaseModel):
        value: Optional[str] = None

        @field_serializer("value")
        def _mask_nested(self, value: Optional[str]) -> Optional[str]:
            return "***" if value else None

    class SyntheticItemPublic(BaseModel):
        id: int
        name: str
        direct_secret: Optional[SecretStr] = None
        binary_secret: Optional[SecretBytes] = None
        nested_secret: Optional[List[NestedSecret]] = None
        nested_excluded: Optional[NestedExcluded] = None
        nested_serialized: Optional[NestedSerialized] = None
        serializer_masked: Optional[str] = None
        top_excluded: Optional[str] = Field(default=None, exclude=True)

        @field_serializer("serializer_masked")
        def _mask_field(self, value: Optional[str]) -> Optional[str]:
            return "***" if value else None

    class SyntheticItem(ActiveRecordMixin, BaseModel):
        id: Optional[int] = None
        name: str = ""
        db_only_secret: Optional[str] = None
        direct_secret: Optional[str] = None
        binary_secret: Optional[bytes] = None
        nested_secret: Optional[List[NestedSecret]] = None
        nested_excluded: Optional[NestedExcluded] = None
        nested_serialized: Optional[NestedSerialized] = None
        serializer_masked: Optional[str] = None
        top_excluded: Optional[str] = None

    SyntheticItem.__module__ = mod_name
    SyntheticItemPublic.__module__ = mod_name
    mod.SyntheticItem = SyntheticItem
    mod.SyntheticItemPublic = SyntheticItemPublic

    projected = SyntheticItem._project_watch_changed_fields(
        {
            "id": (1, 2),
            "name": ("a", "b"),
            "db_only_secret": ("s1", "s2"),
            "direct_secret": ("s1", "s2"),
            "binary_secret": (b"s1", b"s2"),
            "nested_secret": ([{"token": "s1"}], [{"token": "s2"}]),
            "nested_excluded": ({"hidden": "s1"}, {"hidden": "s2"}),
            "nested_serialized": ({"value": "s1"}, {"value": "s2"}),
            "serializer_masked": ("s1", "s2"),
            "top_excluded": ("s1", "s2"),
        }
    )
    assert projected == {"id": (1, 2), "name": ("a", "b")}

    class ModelSerializerItemPublic(BaseModel):
        name: str

        @model_serializer
        def _serialize_all(self):
            return {"name": self.name}

    class ModelSerializerItem(ActiveRecordMixin, BaseModel):
        name: str = ""
        __watch_extra_changed_fields__: ClassVar[Tuple[str, ...]] = ("safe_hint",)

    ModelSerializerItem.__module__ = mod_name
    ModelSerializerItemPublic.__module__ = mod_name
    mod.ModelSerializerItem = ModelSerializerItem
    mod.ModelSerializerItemPublic = ModelSerializerItemPublic

    assert ModelSerializerItem._project_watch_changed_fields(
        {"name": ("a", "b"), "safe_hint": (1, 2)}
    ) == {"safe_hint": (1, 2)}

    class NoPublicItem(ActiveRecordMixin, BaseModel):
        name: str = ""

    NoPublicItem.__module__ = mod_name
    mod.NoPublicItem = NoPublicItem
    assert NoPublicItem._project_watch_changed_fields({"name": ("a", "b")}) == {}
