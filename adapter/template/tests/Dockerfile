# Verifier image for one task: the pinned base image (upstream graders and
# their locked dependencies) plus this task's tests. Harbor does not upload
# tests/ to a separate verifier that brings its own image, so they are copied
# in here.
FROM --platform=linux/amd64 {{base_image}}

COPY . /tests/
