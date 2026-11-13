#!/usr/bin/env python
import argparse
import pickle
from pathlib import Path

import pandas as pd
from catboost import CatBoostRanker
from xgboost import XGBRanker


CAT_PARAMS = dict(
    loss_function='YetiRank',
    iterations=500,
    depth=7,
    learning_rate=0.06686671048830767,
    l2_leaf_reg=0.1,
    random_seed=42,
    task_type='CPU',
    thread_count=8,
    use_best_model=False,
    allow_writing_files=False,
)

XGB_PARAMS = dict(
    objective='rank:ndcg',
    tree_method='hist',
    device='cpu',
    ndcg_exp_gain=True,
    lambdarank_pair_method='topk',
    lambdarank_num_pair_per_sample=10,
    n_estimators=4000,
    max_depth=4,
    learning_rate=0.020193976506087032,
    reg_lambda=25.215116809209466,
    min_child_weight=2.112370253491722,
    subsample=1.0,
    colsample_bytree=1.0,
    random_state=42,
    n_jobs=8,
)


def train(data_dir, model_file):
    data = pd.read_csv(Path(data_dir) / 'train.csv').sort_values('QueryId', kind='stable')
    features = [column for column in data.columns if column not in ('QueryId', 'Label')]
    cat = CatBoostRanker(**CAT_PARAMS)
    cat.fit(data[features], data['Label'], group_id=data['QueryId'], verbose=500)
    xgb = XGBRanker(**XGB_PARAMS)
    xgb.fit(data[features], data['Label'], qid=data['QueryId'].to_numpy(), verbose=False)
    with open(model_file, 'wb') as stream:
        pickle.dump((cat, xgb), stream)


def predict(data_dir, model_file, submission_file):
    test = pd.read_csv(Path(data_dir) / 'test.csv')
    with open(model_file, 'rb') as stream:
        cat, xgb = pickle.load(stream)
    features = test[cat.feature_names_]
    scores = pd.DataFrame({'cat': cat.predict(features, thread_count=8), 'xgb': xgb.predict(features)})
    ranks = scores.groupby(test['QueryId'].to_numpy()).rank(method='average', pct=True)
    submission = pd.DataFrame({'ObjectId': test['ObjectId'], 'Score': ranks.mean(axis=1)})
    submission.to_csv(submission_file, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--model_file', required=True)
    parser.add_argument('--submission_file')
    parser.add_argument('data_dir')
    args = parser.parse_args()

    if args.train:
        train(args.data_dir, args.model_file)
    else:
        if args.submission_file is None:
            parser.error('без --train нужен --submission_file')
        predict(args.data_dir, args.model_file, args.submission_file)


if __name__ == '__main__':
    main()
