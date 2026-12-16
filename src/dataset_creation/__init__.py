"""Conversion of public forecasting datasets into two tasks.

Task 1  context retrieval for forecasting: a question at T0, its outcome y at T1,
        a corpus of documents available before T0, gold documents for predicting y.
Task 2  deviation-cause evidence retrieval: Task 1 plus a reference prediction y_hat
        (a human or institutional expectation attested in a pre-T0 document), the
        causes K_c that explain y != y_hat, and the relevance r(d, k) of pre-T0
        documents to each cause.

See experiments/dataset_creation/README.md for the stages.
"""
