#!/usr/bin/env bash
# Download COCO annotations and val2017 photos (1.1 GB) to /tmp/dlv2_coco_42, where the scripts look for them.
set -euo pipefail
T=/tmp/dlv2_coco_42
mkdir -p "$T" /tmp/coco_train_dev/images
fetch() {
  if [[ ! -f "$T/$2" ]]; then
    curl -fsS --retry 3 "https://s3.amazonaws.com/images.cocodataset.org/$1" -o "$T/$2.part"
    mv "$T/$2.part" "$T/$2"
  fi
  echo "$3  $T/$2" | md5sum -c -
}
fetch annotations/annotations_trainval2017.zip annotations.zip f4bbac642086de4f52a3fdda2de5fa2c
fetch zips/val2017.zip val.zip 442b8da7639aecaf257c1dceb8ba8c80
unzip -nq "$T/val.zip" -d "$T"
echo "$(ls "$T/val2017" | wc -l) photos in $T/val2017"
