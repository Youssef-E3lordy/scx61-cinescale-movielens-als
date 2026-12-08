# Offline sample

The MovieLens 100K ratings, committed so the demo, the correctness test and the serial baseline all run with no network and no 250 MB download.

- Source: MovieLens 100K, GroupLens Research, University of Minnesota (`files.grouplens.org/datasets/movielens/ml-100k.zip`, `u.data`), 100,000 ratings from 943 users on 1,682 films, 19 September 1997 - April 1998.
- Layout: the standard `userId,movieId,rating,timestamp`, rows sorted by user then time, so a run is reproducible.
- Size: about 2.1 MB, inside the 5 MB limit for committed data.
- Why this set and not a smaller slice: a 250-user slice leaves roughly 17 ratings per film, and a rank-20 model then memorises the training rows instead of learning anything that transfers. That version scored worse than predicting the global mean; the full 100K set is the smallest one that gives the baseline a fair fight. See `docs/FAILURE_LOG.md`.
- It is a demo and test fixture, not the measurement: the extension's numbers come from the full 100K / 1M / 10M sets fetched by `data/download.sh`.
