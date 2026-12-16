"""Build compact per-process runtime bundles from an existing catalog and epoch plan."""

from collections.abc import Callable
import time

from etils import epath
import tyro

from optimist_data.rolling_fragments import plan as rolling_fragment_plan


def _progress_reporter(phase: str) -> Callable[[int, int], None]:
    started_at = time.monotonic()

    def report(completed: int, total: int) -> None:
        elapsed_seconds = time.monotonic() - started_at
        hosts_per_minute = completed / elapsed_seconds * 60
        eta_minutes = (total - completed) / hosts_per_minute
        print(
            f"{phase}: {completed}/{total} ({completed / total:.1%}) | "
            f"elapsed={elapsed_seconds / 60:.1f}m | rate={hosts_per_minute:.2f} hosts/min | "
            f"eta={eta_minutes:.1f}m",
            flush=True,
        )

    return report


def main(
    catalog_path: str,
    epoch_plan_path: str,
    output_directory: str,
) -> None:
    catalog = rolling_fragment_plan.load_catalog(epath.Path(catalog_path))
    epoch_plan = rolling_fragment_plan.load_epoch_plan(epath.Path(epoch_plan_path))
    bundles = rolling_fragment_plan.build_host_runtime_bundles(
        catalog,
        epoch_plan,
        progress_callback=_progress_reporter("Built host runtime bundles"),
    )
    output = epath.Path(output_directory)
    rolling_fragment_plan.write_host_runtime_bundles(
        bundles,
        output,
        _bundles_are_validated=True,
        progress_callback=_progress_reporter("Wrote host runtime bundles"),
    )
    total_size = sum((output / f"process-{index:05d}.pickle").stat().length for index in range(len(bundles)))
    print(f"Wrote {len(bundles):,} host runtime bundles to {output}")
    print(f"Catalog: {catalog.catalog_id}")
    print(f"Epoch plan: {epoch_plan.plan_id}")
    print(f"Total bundle bytes: {total_size:,}")


if __name__ == "__main__":
    tyro.cli(main)
