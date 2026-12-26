IMAGOR_BASE_IMAGE ?= ghcr.io/cshum/imagor-base:vips8.18.8-r23

build:
	go build -o bin/imagorvision ./cmd/imagorvision/main.go

test:
	go clean -testcache && go test -race -coverprofile=profile.cov ./...

dev: build
	./bin/imagorvision -debug -imagor-unsafe -vision-face-detector

help: build
	./bin/imagorvision -h

get:
	go get -v -t -d ./...

docker-dev-build:
	docker build --build-arg BASE_IMAGE=$(IMAGOR_BASE_IMAGE) --build-arg DEV_BASE_IMAGE=$(IMAGOR_BASE_IMAGE)-dev -t imagorvision:dev .

docker-dev-run:
	touch .env
	docker run --rm -p 8000:8000 --env-file .env imagorvision:dev -debug -imagor-unsafe -vision-face-detector

docker-dev: docker-dev-build docker-dev-run
