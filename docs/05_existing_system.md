# 5. Existing System
* **Manual diagnosis** by farmers or extension officers: subjective, requires expertise and travel, and is slow at scale.
* **Laboratory tests** (culture, PCR): accurate but expensive and slow.
* **Basic ML/CNN notebooks or single-model scripts**: show a class label only, usually without confidence handling, explanation, input validation, history, or a user interface; often evaluated on one random split that can leak near-duplicate images.
* The reference paper's system demonstrates a lightweight CNN with Grad-CAM and deployment, but compares fewer models and does not describe a full application with history, dashboard and model selection (verify against the paper).
