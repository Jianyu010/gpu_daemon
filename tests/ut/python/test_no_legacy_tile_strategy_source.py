from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def test_legacy_tile_strategy_plane_is_removed_from_active_source():
    roots = ("include", "src", "models", "tests", "python", "scripts")
    ignored_parts = {"migrate"}
    forbidden = (
        "REGISTER_TILE_STRATEGY",
        "TileStrategy",
        "HostTileStrategyFor",
        "Plane::TileStrategy",
        "g_tile_strategy",
        # PR #183 renamed rather than removed these; the follow-up cleanup
        # deleted them outright. They must never reappear in the SDK surface.
        "StageTilePlan",
        "DecodedTile",
        "PlanRect2D",
        "RectTopologyValidator",
        "LegacyStageGeometry",
        "LegacyStageTileInput",
        "LegacyStagePlanFn",
        "LegacyStageDecodeFn",
        "DefaultLegacyPlan",
        "DefaultLegacyDecode",
        "LegacyGeometryFor",
        "BeginRectTopologyValidation",
        "AddRectTopologyTile",
        "FinishRectTopologyValidation",
        "DecodeRect2D",
        "ResolveRectDependencies",
        "DependencyKeysInPlan",
    )
    hits = []
    for root in roots:
        for path in (ROOT / root).rglob("*"):
            if not path.is_file() or any(part in ignored_parts for part in path.parts):
                continue
            if path.resolve() == Path(__file__).resolve():
                continue
            if path.suffix not in {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".py", ".sh", ".md"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for symbol in forbidden:
                if symbol in text:
                    hits.append(f"{path.relative_to(ROOT)}: {symbol}")
    assert not hits, "legacy tile-strategy plane remains:\n" + "\n".join(hits)
