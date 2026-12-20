"""Stage source, step 1, download: each release into data_raw/<dataset>/.

From its hub when it has one (openforesight, worldreasoner, drcik); else the dataset's module says
what to place where (reform). A release already there is not fetched again.
"""

from dataset_creation import registry
from dataset_creation.pipeline.context import StageContext


def run(ctx: StageContext) -> str:
    return registry.step(ctx.dataset, "download").download(ctx.cfg)
