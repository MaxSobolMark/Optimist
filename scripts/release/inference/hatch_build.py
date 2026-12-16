"""Build an inference wheel from the source checkout, independent of the training workspace resolver."""

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class InferenceBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict) -> None:
        root = Path(self.root).resolve().parents[2]
        files = build_data["force_include"]
        for source in (
            "src/optimist",
            "packages/optimist-client/src/optimist_client",
            "packages/optimist-core/src/optimist_core",
            "packages/optimist-data/src/optimist_data",
            "third_party/maxdiffusion/src/maxdiffusion",
            "apps/planner_harness",
        ):
            directory = root / source
            if not directory.is_dir():
                raise FileNotFoundError(f"Build from the complete Optimist checkout. Missing {directory}")
            base = root if source.startswith("apps/") else directory.parent
            for path in directory.rglob("*.py"):
                relative = path.relative_to(base)
                testing = (
                    "tests" in relative.parts
                    or "_test_fixtures" in relative.parts
                    or path.name.startswith("test_")
                    or path.name.endswith("_test.py")
                )
                if not testing and "tpu" not in relative.parts and path.name != "conftest.py":
                    path.resolve().relative_to(directory.resolve())
                    files[str(path)] = str(relative)

        for name in ("argus_step_vocabulary.json.gz", "yam.urdf"):
            files[str(root / "packages/optimist-core/src/optimist_core" / name)] = f"optimist_core/{name}"
        for path in (
            "apps/planner_harness/console/index.html",
            "apps/planner_harness/planner/FLORA.md",
            "apps/planner_harness/rigs/example.json",
            "apps/planner_harness/models.json",
            "third_party/i2rt_yam/yam.urdf",
            "third_party/maxdiffusion/LICENSE",
            "scripts/convert_ltx25_backbone.py",
            "scripts/release/launch.py",
            "scripts/release/ltx_assets.py",
            "scripts/release/model_package.py",
        ):
            files[str(root / path)] = path
        for name in ("LICENSE", "LICENSE_GEMMA.txt"):
            files[str(root / name)] = f"optimist/{name}"
        notices = root / "docs/release"
        files[str(notices / "notices.md")] = "optimist/notices.md"
        for name in ("LICENSE-LTX-2.x.txt", "LTX-AUP.pdf"):
            files[str(notices / name)] = f"optimist/weight_terms/{name}"
