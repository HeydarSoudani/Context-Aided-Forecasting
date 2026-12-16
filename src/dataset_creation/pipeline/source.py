"""Stage source: download the source release if missing, map its records to ``Case``.

No filtering here: every source record becomes a case, so the funnel starts at the
release's own size. Filtering is stage prepare.
"""

from dataset_creation.pipeline.funnel import StageResult


def run(ctx) -> StageResult:
    ctx.source.download(ctx.paths, ctx.cfg)
    cases = ctx.source.load(ctx.paths, ctx.cfg)
    if ctx.limit is not None:
        cases = cases[:ctx.limit]
    n = ctx.write_output(cases)
    splits: dict[str, int] = {}
    for c in cases:
        splits[c.split] = splits.get(c.split, 0) + 1
    return StageResult(n_in=n, n_out=n, extra={"splits": splits, "source": ctx.source.INFO})
