#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ДЗ 2. Текстовое ранжирование — BM25F.

Запуск:
    ./solution.py --submission_file=submission.csv PATH-TO-DATA
"""

import argparse
import csv
import math
import os
from timeit import default_timer as timer

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


def read_queries(path):
    """QueryId -> QueryText."""
    queries = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            query_id, text = line.rstrip('\n').split('\t', 1)
            queries[int(query_id)] = text
    return queries


def read_qrels(path):
    """QueryId -> {DocumentId -> Label}. Формат строки: QueryId 0 DocumentId Label."""
    qrels = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            query_id, _, doc_id, label = line.split()
            qrels.setdefault(int(query_id), {})[doc_id] = int(label)
    return qrels


def read_docs(path, doc_ids=None):
    """DocumentId -> (URL, Title, Body). Если передан doc_ids, читает только эти документы."""
    docs = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            fields = line.rstrip('\n').split('\t')
            fields += [''] * (4 - len(fields))
            doc_id, url, title, body = fields[:4]
            if doc_ids is None or doc_id in doc_ids:
                docs[doc_id] = (url, title, body)
    return docs


def dcg_at_k(relevances, k=10):
    return sum(
        (2 ** relevance - 1) / math.log2(rank + 2)
        for rank, relevance in enumerate(relevances[:k])
    )


def mean_ndcg_at_k(scores, qrels, k=10):
    values = []
    for query_id in sorted(qrels):
        doc_relevances = qrels[query_id]
        doc_scores = scores[query_id]
        ranked_docs = sorted(doc_relevances, key=lambda doc_id: (-doc_scores[doc_id], doc_id))
        ideal_docs = sorted(doc_relevances, key=lambda doc_id: (-doc_relevances[doc_id], doc_id))
        relevances = [doc_relevances[doc_id] for doc_id in ranked_docs]
        ideal_relevances = [doc_relevances[doc_id] for doc_id in ideal_docs]
        ideal_dcg = dcg_at_k(ideal_relevances, k)
        values.append(dcg_at_k(relevances, k) / ideal_dcg if ideal_dcg else 0.0)
    return float(np.mean(values))


def bm25f_matrix(
    title_tf,
    title_lengths,
    body_tf,
    body_lengths,
    idf,
    title_weight,
    k1,
    b_title,
    b_body,
):
    def field_part(tf, lengths, b):
        weights = tf.tocoo(copy=True)
        weights.data = weights.data / (1.0 - b + b * lengths[weights.row] / lengths.mean())
        return weights.tocsr()

    pseudo_tf = (
        title_weight * field_part(title_tf, title_lengths, b_title)
        + field_part(body_tf, body_lengths, b_body)
    ).tocoo()
    pseudo_tf.data = (
        idf[pseudo_tf.col] * pseudo_tf.data * (k1 + 1.0)
        / (pseudo_tf.data + k1)
    )
    return pseudo_tf.tocsr()


def score_cases(weight_matrix, cases):
    scores = {}
    for query_id, query_doc_ids, rows, term_indices in cases:
        query_scores = np.asarray(
            weight_matrix[rows][:, term_indices].sum(axis=1)
        ).ravel()
        scores[query_id] = dict(zip(query_doc_ids, query_scores))
    return scores


def main():
    parser = argparse.ArgumentParser(description='Text ranking homework solution')
    parser.add_argument('--submission_file', required=True, help='куда записать сабмишн для Kaggle')
    parser.add_argument('data_dir', help='папка с данными соревнования')
    args = parser.parse_args()

    start = timer()
    train_queries = read_queries(os.path.join(args.data_dir, 'vkmarco-doctrain-queries.tsv'))
    train_qrels = read_qrels(os.path.join(args.data_dir, 'vkmarco-doctrain-qrels.tsv'))
    test_queries = read_queries(os.path.join(args.data_dir, 'vkmarco-doceval-queries.tsv'))
    with open(os.path.join(args.data_dir, 'objects.csv'), encoding='utf-8') as f:
        objects = [(int(r['ObjectId']), int(r['QueryId']), r['DocumentId']) for r in csv.DictReader(f)]

    required_doc_ids = {doc_id for _, _, doc_id in objects}
    required_doc_ids.update(doc_id for qrels in train_qrels.values() for doc_id in qrels)
    docs = read_docs(os.path.join(args.data_dir, 'vkmarco-docs.tsv'), required_doc_ids)

    doc_ids = sorted(docs)
    doc_rows = {doc_id: row for row, doc_id in enumerate(doc_ids)}
    vectorizer = CountVectorizer(dtype=np.float32)
    vectorizer.fit(docs[doc_id][1] + ' ' + docs[doc_id][2] for doc_id in doc_ids)
    title_counts = vectorizer.transform(docs[doc_id][1] for doc_id in doc_ids)
    body_counts = vectorizer.transform(docs[doc_id][2] for doc_id in doc_ids)
    doc_counts = title_counts + body_counts
    train_query_ids = sorted(train_queries)
    train_query_counts = vectorizer.transform(train_queries[query_id] for query_id in train_query_ids)
    del docs

    doc_count = doc_counts.shape[0]
    title_lengths = np.asarray(title_counts.sum(axis=1)).ravel()
    body_lengths = np.asarray(body_counts.sum(axis=1)).ravel()
    document_frequencies = np.bincount(doc_counts.indices, minlength=doc_counts.shape[1])
    bm25_idf = np.log(
        (doc_count - document_frequencies + 0.5) / (document_frequencies + 0.5) + 1.0
    ).astype(np.float32)

    train_cases = []
    for query_row, query_id in enumerate(train_query_ids):
        query_doc_ids = list(train_qrels[query_id])
        rows = [doc_rows[doc_id] for doc_id in query_doc_ids]
        train_cases.append((query_id, query_doc_ids, rows, train_query_counts[query_row].indices))

    final_weights = bm25f_matrix(
        title_counts,
        title_lengths,
        body_counts,
        body_lengths,
        bm25_idf,
        title_weight=3.0,
        k1=1.0,
        b_title=0.5,
        b_body=0.75,
    )
    train_scores = score_cases(final_weights, train_cases)
    train_ndcg = mean_ndcg_at_k(train_scores, train_qrels)
    print(f'BM25F train nDCG@10 = {train_ndcg:.6f}')

    objects_by_query = {}
    for object_id, query_id, doc_id in objects:
        objects_by_query.setdefault(query_id, []).append((object_id, doc_id))

    test_query_ids = sorted(test_queries)
    test_query_counts = vectorizer.transform(test_queries[query_id] for query_id in test_query_ids)
    scores = {}
    for query_row, query_id in enumerate(test_query_ids):
        query_objects = objects_by_query[query_id]
        rows = [doc_rows[doc_id] for _, doc_id in query_objects]
        term_indices = test_query_counts[query_row].indices
        query_scores = np.asarray(
            final_weights[rows][:, term_indices].sum(axis=1)
        ).ravel()
        for (object_id, _), score in zip(query_objects, query_scores):
            scores[object_id] = float(score)

    with open(args.submission_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['ObjectId', 'Score'])
        for object_id, _, _ in objects:
            writer.writerow([object_id, scores[object_id]])

    print(f'finished, elapsed = {timer() - start:.3f}')


if __name__ == '__main__':
    main()
