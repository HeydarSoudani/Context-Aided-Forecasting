"""Stage human (stage 6): people check a sample of what the LLM steps decided. No LLM.

  1. sample   the items to check, drawn once and then kept                                         (sample.py)
  2. write    human.jsonl, llm.jsonl; from the answers so far: report.md, disagreements.jsonl       (report.py)

People answer on a local page: python -m dataset_creation.stages.human (__main__.py, ui.py, page.html). Every question and
answer is worded in questions.yaml, the instructions are guideline.html. After they have answered, run the stage
again: it keeps the sample and writes the report.

Three kinds of items. The page asks all grades of pairs first and opens the rest after them, since the rest shows the outcomes:
  pair      a target (a cause or a development) and a document from before T0, as the judge of stage relevance read
            them. The same grades; later, with the outcome shown, whether the document reveals it
  article   a document from after the outcome, as step extract of stage causes read it. The same grades: the only
            check that can find causes the LLM missed
  case      y_hat and T0; every cause with its quotes; every development, also those relevance found no document for
Pairs and articles are drawn from every case the LLM has read, in equal numbers per grade. How many there are of each
grade is kept, so that the report can say what the whole looks like. Cases are drawn at random.

Files, in data_build/6_human/<dataset>/:
  human.jsonl          one row per item: all the page shows of it. The LLM's answer is not in it
  llm.jsonl            one row per item: what the LLM answered (the page never reads it), and its stratum
  population.json      kind -> stratum -> how many there are
  disagreements.jsonl  where people differ, or the majority and the LLM do
and data_build/6_human/report.md, of all datasets (Dr-CiK apart). The answers are not there but in src/dataset_creation/annotations/human/<name>.jsonl (tracked
by git, one file per person, append only): data_build/ can be deleted and built again, the work of people cannot.

The sample grows and never changes. Without numbers a run keeps the one there is (the first run draws all cases, 40
pairs and 10 articles per dataset); with a larger --human-cases, --human-pairs or --human-articles items
are added after the others; a smaller number removes none, and neither does another run of an earlier stage. The id of
an item is made of what it shows, so an answer always belongs to exactly what the person saw. To draw a new sample
delete the dataset's folder; the answers to items that are drawn again still count.

The answers measure. They change no label and exclude no case.
"""

from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.pipeline.runner import run_steps
from dataset_creation.stages.human import report, sample


def run(ctx) -> StageResult:
    return run_steps(ctx, {"sample": sample.run, "write": report.write})
