IMAGE_NAME := data-preparation-project
CONTAINER_NAME := data-preparation-container
APP_DIR := $(shell pwd)/app

build:
	docker build -t $(IMAGE_NAME) .

run:
	docker run -it --rm --name $(CONTAINER_NAME) -v "$(APP_DIR):/app" $(IMAGE_NAME)

clean:
	docker system prune -f

help:
	@echo "Usage:"
	@echo "  make build       Build the Docker image"
	@echo "  make run         Run the container"
	@echo "  make stop        Stop and remove the container"
	@echo "  make clean       Remove unused Docker resources"
