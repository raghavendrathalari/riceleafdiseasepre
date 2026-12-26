# 13. Limitations
* A separate rice-leaf vs. other-image verifier screens uploads using field-study rice images and COCO negatives. It can
  still miss non-rice images or reject unusual rice photos; random held-out metrics are not independent field validation.
* Seven disease/health classes are used by the expanded field-study model; legacy checkpoints may have fewer classes.
* Performance depends on dataset quality and may drop on field photographs different from the training data.
* Grad-CAM is an approximate explanation, not proof of correct reasoning.
* Disease information is general and not a prescription; chemical control advice is deliberately generic.
* Local single-user deployment (SQLite, no authentication) – not hardened for public internet use.
* ImageNet weights require an internet download at training time.
