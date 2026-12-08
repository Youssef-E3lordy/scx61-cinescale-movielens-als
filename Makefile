# CineScale — common tasks. `make help` lists them.
.DEFAULT_GOAL := help

IMAGE := cinescale/spark:3.5.3
SAMPLE := data/sample/ratings.csv

help:
	@sed -n 's/^## //p' $(MAKEFILE_LIST)

## up            build the image and start master + 2 workers
up:
	docker compose up -d --build
	docker compose ps

## down          stop the cluster
down:
	docker compose down

## ps            show cluster containers
ps:
	docker compose ps

## sample        check the committed offline sample
sample:
	@test -s $(SAMPLE) && echo "sample ok: $$(( $$(wc -l < $(SAMPLE)) - 1 )) ratings"

## serial        single-process ALS baseline on the sample
serial:
	python3 src/serial/als_serial.py --ratings $(SAMPLE)

## distributed   Spark ALS on the cluster, same sample
distributed:
	docker compose exec spark-master spark-submit --master spark://spark-master:7077 \
	  /opt/cinescale/src/distributed/als_spark.py --ratings /opt/cinescale/$(SAMPLE)

## test          correctness tests (serial half runs anywhere)
test:
	python3 -m unittest tests.test_correctness -v

## bench         full benchmark into benchmarks/results.csv
bench:
	bash benchmarks/run_benchmarks.sh

## data          fetch the full MovieLens datasets
data:
	bash data/download.sh

## charts        regenerate docs/speedup.png from benchmarks/results.csv
charts:
	python3 scripts/make_charts.py

## slides        regenerate docs/slides.pdf
slides:
	python3 scripts/make_slides.py

.PHONY: help up down ps sample serial distributed test bench data charts slides
