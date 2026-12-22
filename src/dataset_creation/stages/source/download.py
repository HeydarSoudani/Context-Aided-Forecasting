"""Stage source, step 1, download: each release into data_raw/<dataset>/.

From its hub when it has one (openforesight, worldreasoner, drcik); else the dataset's module says
what to place where (reform). A release already there is not fetched again.
"""

from dataset_creation.pipeline.context import StageContext
from dataset_creation.stages.source import contract


def run(ctx: StageContext) -> str:
    return contract.download(ctx.dataset)(ctx.cfg)
