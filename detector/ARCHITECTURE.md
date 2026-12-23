# Detector architecture

The detector watches video sources, groups object observations into events, checks events locally and optionally with a vision language model, and archives or delivers the result.

It is a small hexagonal application. Event decisions are isolated from I/O, and dependencies point inward, following the [Clean Architecture dependency rule](https://blog.cleancoder.com/uncle-bob/2012/08/13/the-clean-architecture.html). Application use cases (`DetectionPipeline.process`, `EventDelivery.deliver`) define the ports they need in `application/ports.py`; adapters implement them; bootstrap constructs everything explicitly. There is no injection framework and no interface per class: a protocol exists where there is a real I/O boundary, and event rules are ordinary functions and dataclasses.

## Dependency direction

```text
cli -> bootstrap -> runtime + concrete adapters
                       |
                       v
                  application -> domain
                       ^            ^
                       |            |
                    adapters -------+
```

| Package | Owns |
| --- | --- |
| `domain` | Frozen observation and event records, confidence rules, event windows, cooldown, verification outcomes. No I/O; time comes from the caller. |
| `application` | The order of inference, event assembly, verification and export, through narrow protocols. |
| `adapters` | Video input, YOLO, DINO, VLM requests, recognising individuals, image and video encoding, event files, HTTP and Telegram, health pings, platform inference setup. |
| `configuration` | Pydantic input models, normalization, file loading and schema production. Models do not inspect hardware or read files at import. |
| `runtime` | Execution and supervision: one aggregation owner and one ordered delivery worker per detector, plus the optional health monitor. |
| `bootstrap` | Turning validated configuration into policies and concrete integrations, and their cleanup scopes. |
| `following` | The part of that for [individuals](#individuals): their models, the register, the places that name them, and who follows them on each camera. |
| `cli` | Arguments, logging scope, configuration errors, signals and exit status. Importing it is safe. |

`EventAssembler` and `Cooldown` hold deterministic state, so the domain is not stateless; it still performs no I/O. Image fields are annotated `NDArray[np.uint8]` under `TYPE_CHECKING`: the domain keeps useful types without loading NumPy or touching pixels. That annotation in `domain.models` is the only third-party dependency the core is allowed. To avoid keeping gigabytes of raw frames in an open window without importing a codec, `EventAssembler` accepts an optional image-compression callback: it keeps only the current highest-scoring observation raw and stores other window observations as compressed bytes.

Adapters are grouped by responsibility:

```text
adapters/
├── exporters/     disk, archive_metadata, telegram, webhook
├── sources/       files, streams
├── inference/     model assets, ONNX providers, YOLO, prepared models and engines
├── individuals/   who the tracked individuals are: tracks, names, places, readers, shared floors, matching
├── media/         images, video, event attachments
├── health.py      periodic pings, supervised by runtime
├── diagnostics.py log formatting, redaction, rotation, configuration summaries
├── http.py        transport shared by exporters and health
├── live_preview.py, operational_status.py   desktop integration
└── vlm.py         event verification and its connection check
```

Exporters, sources, inference and individuals never import one another, directly or indirectly; bootstrap connects them through application ports. Media and HTTP are shared. Archive metadata sits beside the disk exporter because it defines the public archive format. Package initializers do not re-export their children: import the module that owns an operation.

[`.importlinter`](.importlinter) declares the layers, the forbidden imports, adapter-group independence and acyclic siblings, including imports inside functions and type-checking-only imports. Two test files add what the contracts cannot see. `tests/test_architecture.py` checks that every source file is in the import graph; a folder without `__init__.py` would otherwise escape the rules. `tests/test_import_safety.py` imports the core in a child process and fails if that reads configuration, writes files, opens sockets, starts threads or processes, or loads an inference library. These checks establish structure, not that every responsibility is well placed.

## Where a change belongs

`run_application` builds one worker per detector configuration, with a source, a pipeline and a delivery. The arrows mean "uses"; the pipeline creates its own assemblers, one per `EventPolicy`.

```mermaid
flowchart LR
    Worker["DetectorWorker"] --> Source["FrameSource<br/>FileSource or StreamSource"]
    Worker --> Pipeline["DetectionPipeline"]
    Worker --> Delivery["EventDelivery"]
    Pipeline --> Detector["ObjectDetector<br/>Optional: YoloDetector"]
    Pipeline --> Assembler["EventAssembler"]
    Delivery --> Checks["VerificationPipeline"]
    Checks --> Local["DinoValidator (optional)"]
    Checks --> External["VlmValidator (optional)"]
    Delivery --> Identifier["EventIdentifier<br/>Optional: TrackIdentifier"]
    Delivery --> Destinations["Destination<br/>Exporter and ExportPolicy"]
    Delivery --> Cooldown["Cooldown"]
```

Tests mirror the `domain`, `application` and `adapters` packages.

| Change | Implementation | Tests to start with |
| --- | --- | --- |
| Configuration fields or schema | [configuration](src/aidetector/configuration.py), [schema generation](src/aidetector/schema.py) | [configuration](tests/test_configuration.py), [schemas](tests/test_schemas.py) |
| Event timing | [event assembler](src/aidetector/domain/events.py) | [events](tests/domain/test_events.py) |
| Confidence, cooldown, or domain records | [policy](src/aidetector/domain/policy.py), [models](src/aidetector/domain/models.py) | [policy](tests/domain/test_policy.py), [events and records](tests/domain/test_events.py) |
| Inference/verification sequencing or delivery policy | [pipeline](src/aidetector/application/pipeline.py), [delivery](src/aidetector/application/delivery.py), [ports](src/aidetector/application/ports.py) | [pipeline](tests/application/test_pipeline.py), [delivery](tests/application/test_delivery.py) |
| Startup, shutdown, or worker supervision | [CLI](src/aidetector/cli.py), [bootstrap](src/aidetector/bootstrap.py), [runtime](src/aidetector/runtime.py) | [CLI](tests/test_cli.py), [runtime](tests/test_runtime.py) |
| Managed process recovery | [CLI exit codes](src/aidetector/cli.py), [process manager](../web/src/lib/server/managed-detector.ts) | [CLI](tests/test_cli.py), [process recovery](../web/tests/runtime-recovery.test.ts) |
| Support logs, safe configuration summaries, or log retention | [diagnostics](src/aidetector/adapters/diagnostics.py) | [diagnostics](tests/adapters/test_diagnostics.py), [CLI](tests/test_cli.py), [runtime](tests/test_runtime.py) |
| Launcher readiness and camera health | [status contract](src/aidetector/application/ports.py), [JSON status writer](src/aidetector/adapters/operational_status.py) | [status protocol](tests/adapters/test_operational_status.py), [CLI integration](tests/test_cli.py), [shared capture](tests/adapters/sources/test_shared_streams.py) |
| Live analyzed pictures | [protocol](#live-analyzed-pictures), [live preview adapter](src/aidetector/adapters/live_preview.py), [pipeline](src/aidetector/application/pipeline.py) | [publisher lifecycle](tests/adapters/test_live_preview.py), [pipeline observations](tests/application/test_pipeline.py), [web bridge](../web/tests/live-preview.test.ts) |
| Camera sharing or file sampling | [streams](src/aidetector/adapters/sources/streams.py), [files](src/aidetector/adapters/sources/files.py) | [shared streams](tests/adapters/sources/test_shared_streams.py), [sources and file sampling](tests/adapters/sources/test_sources.py) |
| YOLO, model assets, or ONNX providers | [inference adapters](src/aidetector/adapters/inference/) | [YOLO and SDK lifetime](tests/adapters/inference/test_yolo.py), [ONNX](tests/adapters/inference/test_onnx.py), [model assets](tests/adapters/inference/test_model_assets.py), [model loading](tests/adapters/inference/test_model_loading.py) |
| Inference timing logs | [YOLO adapter](src/aidetector/adapters/inference/yolo.py), [streams](src/aidetector/adapters/sources/streams.py), [measurement guide](PERFORMANCE.md) | [timing summary](tests/adapters/inference/test_yolo.py), [shared resize](tests/adapters/sources/test_shared_streams.py) |
| Windows ML startup or provider downloads | [Windows ML helper](src/aidetector/adapters/inference/windows_ml.py), [native startup probe](src/aidetector/adapters/inference/provider_probe.py), [ONNX registration](src/aidetector/adapters/inference/onnx.py) | [process isolation and timeouts](tests/adapters/inference/test_windows_ml.py), [probe inference, exits and timeouts](tests/adapters/inference/test_provider_probe.py), [provider selection and lifetime](tests/adapters/inference/test_onnx.py) |
| Downloaded Windows CUDA runtime | [distribution staging](../distribution/nvidia_runtime.py), [desktop preparation](../web/src/lib/server/nvidia-runtime.ts) | [payload and dependency checks](../distribution/test_nvidia_runtime.py), [process lifecycle](../web/tests/nvidia-runtime.test.ts), [Windows package installation](../web/tests/nvidia-runtime-installed.test.ts) |
| Model conversion or prepared cache | [export settings](src/aidetector/adapters/inference/export_settings.py), [prepared models](src/aidetector/adapters/inference/prepared_models.py) | [conversion/cache contracts](tests/adapters/inference/test_prepared_models.py), [model loading](tests/adapters/inference/test_model_loading.py), [real SDK export](tests/integration/test_model_export.py) |
| Automatic direct TensorRT | [GPU engine cache and background preparation](src/aidetector/adapters/inference/prepared_engines.py), [export worker](src/aidetector/adapters/inference/tensorrt_worker.py), [desktop preparation](../web/src/lib/server/nvidia-runtime.ts) | [preparation, concurrent monitoring, cancellation and fallback](tests/adapters/inference/test_prepared_engines.py), [runtime installation](../web/tests/nvidia-runtime.test.ts), [planned restart and shutdown](../web/tests/runtime-recovery.test.ts) |
| Windows ML compiled models | [compilation, test and cache](src/aidetector/adapters/inference/compiled_models.py), [session selection](src/aidetector/adapters/inference/onnx.py) | [helper, deferral and cancellation](tests/adapters/inference/test_compiled_models.py), [DirectML until compiled](tests/adapters/inference/test_onnx.py) |
| Cropping, annotations, or encoded media | [media adapters](src/aidetector/adapters/media/) | [media](tests/adapters/media/test_media.py) |
| What is opened to follow individuals, and on which cameras | [following](src/aidetector/following.py) | [places](tests/adapters/individuals/test_places.py), [sources](tests/adapters/sources/test_sources.py), [YOLO](tests/adapters/inference/test_yolo.py) |
| Following individuals, their names or their pictures | [tracking](src/aidetector/adapters/individuals/tracking.py), [tracks](src/aidetector/adapters/individuals/tracks.py), [visits](src/aidetector/adapters/individuals/visits.py) | [tracking](tests/adapters/individuals/test_tracking.py), [names given](tests/adapters/individuals/test_words.py), [register](tests/adapters/individuals/test_register.py) |
| Names from a place or a tag | [places](src/aidetector/adapters/individuals/places.py), [exits](src/aidetector/adapters/individuals/exits.py), [Agrigate](src/aidetector/adapters/individuals/agrigate.py), [readers](src/aidetector/adapters/individuals/readers.py) | [places](tests/adapters/individuals/test_places.py), [exits](tests/adapters/individuals/test_exits.py), [Agrigate](tests/adapters/individuals/test_agrigate.py), [readers](tests/adapters/individuals/test_readers.py) |
| Recognising individuals or the naming threshold | [scoring](src/aidetector/adapters/individuals/scoring.py), [calibration](src/aidetector/adapters/individuals/calibration.py), [outliers](src/aidetector/adapters/individuals/outliers.py), [galleries](src/aidetector/adapters/individuals/galleries.py) | [scoring](tests/adapters/individuals/test_scoring.py), [calibration](tests/adapters/individuals/test_calibration.py), [outliers](tests/adapters/individuals/test_outliers.py), [galleries](tests/adapters/individuals/test_galleries.py) |
| Following individuals from camera to camera | [floors](src/aidetector/adapters/individuals/floors.py) | [floors](tests/adapters/individuals/test_floors.py) |
| The map of a floor that cameras share | [maps](src/aidetector/adapters/individuals/maps.py), [views](src/aidetector/adapters/individuals/views.py), [who is where on it](../web/src/lib/barn-map.ts) | [maps](tests/adapters/individuals/test_maps.py), [views](tests/adapters/individuals/test_views.py), [who is where on it](../web/tests/barn-map.test.ts) |
| Local event checks: trained model and reviews | [DINO adapter](src/aidetector/adapters/dino.py), [embedding model](src/aidetector/adapters/individuals/embedding.py) |
| VLM responses, fallback or connection check | [VLM adapter](src/aidetector/adapters/vlm.py) | [VLM validation and connection check](tests/adapters/test_vlm.py) |
| Archive format or publication | [disk](src/aidetector/adapters/exporters/disk.py), [metadata](src/aidetector/adapters/exporters/archive_metadata.py) | [disk](tests/adapters/exporters/test_disk.py), [reference flow](tests/test_reference_flow.py), [schemas](tests/test_schemas.py) |
| Telegram, webhooks, or health requests | [Telegram](src/aidetector/adapters/exporters/telegram.py), [webhook](src/aidetector/adapters/exporters/webhook.py), [health](src/aidetector/adapters/health.py) | [exporters and HTTP](tests/adapters/exporters/test_exporters.py), [health](tests/adapters/test_health.py) |

## Vocabulary

The detector has one model: turn footage from a source into a completed event, obtain its verification outcome, and apply cooldown and export policies. Domain, application and adapters are layers of that one model, not separate bounded contexts. There is no repository, aggregate base class or event bus, because nothing here needs one.

| Term | Meaning |
| --- | --- |
| Source | The configured identity of a camera, stream or file. Event windows and cooldowns are kept per source. |
| `Frame` | An acquired image and its source timestamp, before inference. |
| `Observation` | A frame with matching class scores and optional display boxes. It may be an unscored context frame. |
| Qualifying observation | An observation with a nonempty confidence map after class thresholds. Only these count toward `frames_min`. |
| `BoundingBox` | Image coordinates with an optional label, score and tracker ID. A cropped image is a media result, produced by an adapter. |
| Event window | The assembler's mutable, per-source collection while an event is active. |
| `DetectionEvent` | A completed, nonempty sequence of observations from one source in source-time order. Its best observation has the highest score; ties keep the first. |
| `ValidationResult` | Approved, rejected, unvalidated (no verifier) or failed (verifiers could not answer). |
| `EventResult` | An event, its verification outcome, its ID and, when individuals are recognised, its `Identification`. Delivery outcomes belong to the application's `DeliveryReport`. |
| Sighting | One track's best pictures, kept so a person can name them. |
| `Individual` | A tracked object of an event with the named individuals it resembles most; recognised when the best clears the installation's own threshold. |
| Cooldown | The interval since a class's best eligible observation in an accepted event, per source and class within one detector. |

How the main records relate, with a selection of their fields:

```mermaid
classDiagram
    direction TB

    class EventResult
    class DetectionEvent {
        str source
        Observation best
        float duration
    }
    class Observation {
        datetime date
        NDArray image
        Mapping confidence
        float score
    }
    class BoundingBox {
        int x1
        int y1
        int x2
        int y2
        str label
        float confidence
    }
    class ValidationResult {
        ValidationStatus status
        str error
    }

    EventResult --> "1" DetectionEvent : event
    EventResult --> "1" ValidationResult : validation
    DetectionEvent --> "1..*" Observation : observations
    Observation --> "0..*" BoundingBox : boxes
```

Producers establish invariants once and consumers rely on them: sources and inference supply nonempty, ordered batches; images are `uint8` H×W×3 in BGR order; frozen records borrow arrays and score maps as read-only values. Consumers do not re-validate or copy.

The archive is a public projection for the web application. `EventMetadata` keeps its field names (`detections` is the number of observations including context; `crop` is the best observation's enclosing box) so that internal names can improve without migrating archives.

## Event rules

The order of processing inside one run. Arrows are data and decisions, not imports between modules; an event without class scores has no class cooldown.

```mermaid
flowchart TB
    Camera["Live camera"] --> Pool["StreamPool<br/>One capture per distinct source"]
    Pool --> Subscription["StreamSource<br/>Own sampling, size and buffer"]
    Pool --> Other["Another detector's subscription"]
    File["Video file or image"] --> FileSource["FileSource<br/>Own reader with media time"]

    subgraph Worker["Per detector configuration"]
        subgraph Pipeline["DetectionPipeline"]
            Mode{"YOLO configured?"}
            Inference["YoloDetector"]
            Events["EventAssembler<br/>Context, minimum matches and time window"]
            Snapshot["Latest frame per source<br/>Unscored event at once"]
            Mode -->|yes| Inference
            Inference -->|Observation| Events
            Mode -->|no| Snapshot
        end
        Queue["Bounded queue<br/>Completed events"]
        Allowed{"Cooldown.allows?"}
        Skip["Skip"]
        Verify["EventDelivery<br/>Optional verification, individuals and EventResult"]
        Record["Cooldown.record<br/>Take the outcome into account"]
        Policy["ExportPolicy<br/>Decision per destination"]
        Export["Disk, Telegram and webhook<br/>Through the configured adapters"]

        Events -->|DetectionEvent| Queue
        Snapshot -->|DetectionEvent| Queue
        Queue --> Allowed
        Allowed -->|no| Skip
        Allowed -->|yes| Verify
        Verify -->|EventResult| Record
        Record --> Policy
        Policy -->|allowed destination| Export
    end

    Subscription -->|Frames| Mode
    FileSource -->|Frames| Mode
```

- An event begins with a qualifying observation and may include context that preceded it in the same batch. Boxes alone do not make a frame qualify.
- It closes at its maximum duration, after its inactivity timeout, at EOF, or when shutdown drains the detector. Trailing frames are kept only within the configured trailing time after the last qualifying observation.
- Buffered observations are consumed in timestamp order. Eligible trailing frames before a boundary stay with the closing event; the observation at the boundary starts the next window.
- State never crosses sources. Finite files use media time, so grouping does not depend on machine speed, and each file's EOF closes its own event. Live sources use capture time. `SourceBatch.advance_to` lets an idle live source expire its window; finite sources omit it.
- Without a YOLO model the pipeline emits one unscored event per source batch, holding its latest frame.
- `frames_min`, `time_max` and `timeout` take one value or a value per class, as `cooldown` does; a class a map leaves out has the default, and an unknown class stops the detector at startup. Classes whose values differ make events of their own, each with its own window: a slow class such as `tail_up` then does not hold a fast one back. Each such event keeps only its own classes' scores and boxes; frames without them are its context and trailing frames.
- Cooldown is checked before verification, on the delivery worker, so two events cannot both pass. Delivery needs `frames_min` observations with at least one class outside its cooldown at that observation's timestamp. Each image counts once; unscored context and images containing only classes still in cooldown do not count. Unscored snapshot events bypass this minimum. Bootstrap gives the assembler and cooldown the same minimum.
- Approved and deliberately unvalidated results consume cooldown for classes outside cooldown, using each class's highest-confidence eligible observation (ties keep the first). Eligibility is determined against the previous timers before any timer is updated. Classes still in cooldown keep their timers; rejection and failed verification do not consume cooldown. The complete event and its context remain available to verification, media and exporters.
- Consuming cooldown, a destination's eligibility and a successful delivery are three separate decisions. A failed exporter does not undo acceptance, which keeps the alert cadence when a destination is down.

### Following some classes alongside events

When `yolo.tracking` is a class map, the YOLO adapter calls `predict` once for the active sources. A separate ByteTrack instance per source receives only the classes set to `true`. The Ultralytics Tracker returns only what it follows, which would hold back the classes that start events. It advances on empty detections and pauses when that source is absent. Its IDs refer back to the original detections through the filtered indices, preserving the correspondence with masks. This mode uses boxes for association and omits the tracker's feature-map export. With `"tracking": true`, every class goes through the Ultralytics Tracker described under resource ownership.

`DetectionPipeline` publishes the complete observation to live view and the identity follower. Before event assembly it removes the followed classes from scores and boxes, including context. This keeps tracks out of event crops, cooldowns and delivery. Bootstrap gives the delivery worker an `InsideIdentifier` backed by that same follower. The existing spatial rule can identify individuals inside a large event box. Small details do not inherit an identity just because an animal is nearby.

## Verification and delivery

```mermaid
flowchart LR
    Camera[Camera] --> YOLO[YOLO]
    YOLO --> Events[Event assembly and cooldown]
    Events --> DINO{Local DINO check}
    DINO -->|Rejected| Archive[Archive by default]
    DINO -->|Continue or absent| VLM{VLM check}
    VLM -->|Rejected or failed| Archive
    VLM -->|Approved or absent| Delivery[Identification and destinations]
```

The configuration keys `yolo`, `dino` and `vlm` name different inputs to a fixed sequence. `DetectionPipeline` processes frame batches and assembles events. Only eligible events enter `VerificationPipeline` on the ordered delivery worker. The two optional checks implement `EventValidator` independently. An unvalidated result continues to the next check. A rejection stops verification, and the delivery policies decide which destinations receive the event. The local decision stays attached even if a later VLM rejects the event or fails. The order of keys in JSON has no effect.

The optional `DinoValidator` runs in the delivery worker after the event passes the frame and cooldown rules. Bootstrap shares one CPU embedding session per model and size across detectors and the identity picture selector. Local checks consume ordinary event boxes, so they work with the separate detector presets and with a combined detector whose `tracking` map follows the individuals.

The adapter samples the strongest observation of every class in the event and the first and last with a box, adding a middle observation when those are fewer than three, and judges every box that counts towards the event in them; boxes that are only drawn on the pictures in between are left out. Each crop has the model's margin on each side (its metadata's `margin`, 35% without it), clipped to the image. One run of the model gives every crop's embedding and, for a model with `names`, the probability of each class.

A model with `names` was trained on the detector's own classes and judges by itself. Bootstrap gives the validator the classes the detector raises events for; of those, the ones the model names and the configuration gives a `confidence` are judged. A box counts as real when any judged class reaches its confidence, so a real sign the detector took for another class still counts, while a class this detector does not alert on never does. A box of a class that is not judged has no scores and is never held against the event. The embedding model checks the contract when it opens: outputs called `embedding` and `scores`, one probability from 0 to 1 per name.

The camera's reviews are compared only when every sampled observation has a single box. References use the archived box and unannotated `clean.jpg`. From the 512 most recent recordings in the folders the event is archived in (its disk exporters' `directory`, or its class without one), at most 32 distinct earlier events per side are selected by camera ID and human `review`, whatever their class: a camera's false alarms repeat under different classes, and real events are too rare per class. The archive is checked again for edits on each event. Each worker caches up to 512 vectors by event ID and releases the images. Automated verdicts never supply labels. Each side scores the mean cosine similarity of its three nearest examples (or all available if fewer).

The adapter constructs a `DinoRule` from the model key and settings and supplies one `DinoSample` per box to the domain function `score_dino`, which decides. Reviews go first when every box was compared and all favour the same side at the configured similarity and margin. Otherwise the model decides: real as soon as one box is, false when every box was judged and none is. `DinoReview` records the advice, its `source` and every sample separately from the delivery decision. The bundled cattle presets reject a likely false alarm only with at least three distinct timestamps. Ambiguous detections, boxes that cannot be judged, insufficient references and expected local errors leave the event eligible for delivery.

The four verification outcomes stay distinct everywhere. A configured VLM verifier that fails must never turn into an ordinary unvalidated notification; disk may archive such an event under `unvalidated` with the error recorded. The disk adapter, not the domain, maps outcomes onto the public `approved`, `rejected` and `unvalidated` folders.

A verifier entry runs only when its `key` is not null; a non-null key requires a model. Python reads everything from `config.json` and never resolves the web application's shared connections: the web copies a connection into the detector's `vlm` settings when it saves. An explicitly empty key means an unauthenticated service and prevents environment-key lookup.

Fallback is finite and specific. Provider errors and invalid answers move to the next model; a media encoding failure skips that verifier entry so another strategy can run; exhausting all entries is failed verification. A valid negative answer is final. An unexpected `IndexError` or `ValueError` from the SDK reaches supervision rather than being reported as an unavailable verifier. The answer model has one Boolean field, `detected`, and is both the schema sent to the provider and the validator of its reply.

`EventDelivery` applies each destination's `ExportPolicy` before calling its exporter, so calling an adapter directly would bypass confidence and rejection filtering. Destinations are attempted independently. Expected failures are recorded; an unexpected one stops the worker after the others have been attempted.

Media is encoded once per requested variant and shared between destinations; the cache weakly references its event and is dropped with it. Video decodes JPEG-compressed window frames one at a time and pipes each to FFmpeg as it is prepared, so a second clip is neither held in memory nor written to disk; an attempt to fit a size limit prepares the frames again. Disk events get unique directories and become visible only when media and metadata are complete; strategy `"ALL"` writes already-compressed frame JPEGs directly. Raw pixels are never modified by overlays.

Annotated media are drawn by `annotation.py`, the same for the picture, the cut-out and the video, and as the web application draws them over a live picture. A detection is a box in one colour with a thin dark line around it and what was found, with the confidence, joined to it underneath, or above it at the bottom of the picture. An individual has no box: a dot in its middle, a thin line and its name beside it, on the left where there is room, ending in a tick when it is recognised and in a question mark when it only resembles the names shown, up to three, likeliest first. Sizes follow the width of what is delivered, so a cut-out's labels are as large as a whole picture's, and a name whose individual's middle lies outside a cut-out is left out. Lines are filled rectangles, since OpenCV draws a thick line wider than asked; text is drawn with Pillow in the bundled Inter (`Inter-SemiBold.ttf`, SIL Open Font License), which has Latin, Greek and Cyrillic letters.

## Individuals

`individuals` in `config.json` names the classes whose tracked objects are individuals, such as cows, and says how to tell them apart. It needs a detector that tracks those classes with a segmentation model: an individual is named per track, not per picture, and its outline keeps neighbours in its box out of its pictures. Nothing about a species is built in. Every number that depends on one is a required setting, which an identity preset states.

An individual is known by what someone said of it and by what it looks like:

```mermaid
flowchart LR
    Observation[Observation] --> Tracks["Tracks<br/>one tracker per camera"]
    Tracks --> Someone["Someone<br/>one individual, one or more tracks"]
    Said["A person, a place's exit,<br/>a reader of tags"] -->|word| Someone
    Looks["Pictures compared with<br/>the named sightings"] -->|likeness| Someone
    Someone --> Decide["Decided per camera,<br/>all of them together"]
    Decide --> Shown["Live pictures, events, seen.json"]
    Someone -->|its best pictures| Folder["Sightings<br/>individuals/"]
    Folder -->|named ones| Looks
```

| Module of `adapters/individuals/` | Owns |
| --- | --- |
| `tracking.py` | `TrackIdentifier`: what every observation sets in motion, and who the tracks of a live picture or an event are. `InsideIdentifier`: the same for a detector that follows nobody itself. |
| `tracks.py` | A track, the individual it shows (`Someone`), and when two tracks show the same one. |
| `visits.py` | Which pictures of an individual that came by a name are kept. |
| `naming.py` | Who the individuals on one camera are, decided together. |
| `places.py`, `exits.py`, `agrigate.py` | Names from a place such as a milking robot, finding where it lets individuals out, and Agrigate's farm service, which says who is there. |
| `readers.py` | Names read from the picture, such as the number on an ear tag. |
| `floors.py` | The floor two cameras share, and who is who on it. |
| `maps.py`, `views.py` | That floor from above, for the web application to show who is where, and how each camera hangs above it. |
| `register.py`, `records.py` | The folder shared with the web application, and what its files hold. |
| `galleries.py`, `scoring.py`, `calibration.py`, `outliers.py` | What tracks are compared with, how, from which score on it is a name, and which given names the pictures contradict. |
| `crops.py`, `embedding.py`, `work.py` | Cutting an individual out, running an ONNX image model, and threads for work that detection does not wait for. |

### Tracks and individuals

A tracker gives an individual another number when it loses it for a moment, and every camera has its own tracker. So what is known belongs to the individual (`Someone`), and all tracks that show it share it: its names, its sightings, its pictures' likeness to everyone and whom it was seen beside. Tracks are joined in two ways.

- **On one camera**, a new track goes on where another was lost: first seen soon after (`visit.lost_max`) and near (`visit.lost_distance_max`), outside every place's exit, and alike (`visit.lost_same_min`), clearly more so than any other track it may be. On a recorded hour the same cow came back 0.64 to 0.74 alike and another cow stood at 0.48 and 0.54, so 0.6 is asked. On four recorded hours at two robots, 30 seconds instead of 4 joined 733 tracks instead of 171, but no more let-outs were named and 12% less time carried a name. Without a model that recognises tracks are not joined this way: the likeness model finds different individuals 0.63 and 0.77 alike.
- **Between two cameras**, two tracks are at the same places at the same time, on a floor both cameras see, and look alike. Every place where they are together, or are not, is a vote for or against, and so is how alike they look; they are joined from `cameras.sure_min` on, when they are as much surer of each other than of anyone else. Many cows rest for an hour, so a place where two rest together counts again each minute, three times, and most of what is known comes from where they went.

Nobody marks the floor two cameras share. The middles of the boxes of individuals about as high lie on one plane, so a homography maps them from one picture to the other. It is found from the tracks that were seen at the same time and look most like each other, each the other's best, after taking off what all tracks of a camera have in common: its light and its angle. Many of those are the same individual, and the right map puts them in one place, wherever they were. Maps are drawn from such pairs, and the best must put 10 of the 30 clearest pairs together. Distances are in sizes of a box, because a step far from a camera is a small one in its picture. The maps are kept in `floors.json`. One that is known stays when no better is found, since at night there may be too few to find it by, unless it puts fewer than 3 of the 30 clearest pairs together: then a camera was moved. On the recordings below a right map never had fewer than 5, and one of two other cameras mostly none. Without a model that recognises no floor is found.

- In three hours of the public MmCows barn, whose cows mostly lie or stand, all six pairs of its four cameras found their floor, after 30 to 110 minutes, with a model that never saw those cows. By the labels 109 of the links that followed were right and 4 wrong. With 0.6 instead of 0.5 for `cameras.near_max` it was 142 and 12.
- Most wrong links are of one the other camera did not see, with another nearly where it should be. So a place says nothing where someone about as near has no own place in the other picture. Without that rule it was 147 and 18. A model that was trained on these cows made 186 right links and 4 wrong ones.
- Two real cameras at two robots, which share only a far strip, found it after 61 minutes; 46 links in four hours were right and 1 wrong.
- With the clock of one camera shifted by 31 to 121 minutes no floor was found in 91 runs, with two models. Ten pairs of tracks at one place each can fit a map by chance, so the pairs must have 20 places between them. Comparing with tracks paired at random let 4 of 49 false floors through, and finding the floor again without a part of the pairs 7 to 14: cows lie in rows, and so do those of another hour.
- One track is followed through 10 seconds out of sight. Taken as another after 5, it was many short tracks at one place each, and 15 of 49 shifted runs found a floor.

**The map.** What maps one picture to another does not say how a floor looks from above, and it holds for the middles of individuals, not for the floor under them. So once cameras share a floor, `views.py` works out how each hangs above it: how strongly it zooms, how much its lens bends lines, how far it looks down and hangs askew, how high and where it is and which way it looks. Nobody measures anything: individuals are about as large (`cameras.size`), so how large they are in the picture says how far away they are; the places where two cameras show the same one say how those hang to each other; and most of what is straight in a barn, such as a slat, a rail or a post, runs along one of its walls or upright, which says how a camera looks. The numbers of all cameras that fit this best are found together (Levenberg-Marquardt), first from the individuals alone, starting from what cameras are usually like, and then from the 300 longest straight things in each empty picture too, at the turn of the barn that suits those best. A map is only right when it puts half of the places that each two cameras share together, no further apart than `cameras.near_max`. It then stays as it is, so nothing jumps, until it is not right any more or there are twice as many places to make it from. A new one is kept the same way up. When a camera was moved, its floor is looked at anew first.

The picture under it is what the cameras see while nobody is there: every ten seconds each camera's picture in colour, without the individuals, brings what is kept a step nearer to itself, so what stood there for a while does not stay. A spot counts from five minutes on in which nobody was found there: a cow that lies still for hours is missed for a moment now and then, and a third to half of the time in the public barn. The floor is taken 0.4 of an individual's size below the middles. Every spot of the floor comes from the camera that shows it best, a dark barn is made lighter, and what is light and dark on its floor is made to stand out. The map and its picture are kept in `maps.json` and `map-<name>.webp` each time floors were looked for; the web application puts the boxes it draws anyway on it, by the same sums.

- In the public barn the middles of the cows are 0.6 m from where they were by its 3D labels (half of them; 1.2 m for nine in ten), which is as near as its measured cameras put the same boxes. The cameras look the way they do by its calibration to within about 2 degrees, and hang 0.8 to 1.4 m from where they were measured, in a barn of 24 by 12 m.
- From the individuals alone the two cameras at the robots were 5 to 10 degrees off, so that the walkway they share bent where one picture goes over into the other. With what is straight it runs on, to within about a degree over 15 metres. The same named cow is 0.8 m apart on the two cameras, and 1.6 m for one in ten.
- The floor of the public barn is 0.2 m from where its calibration has it (half of what the cameras show within 13 m; 0.4 m for nine tenths). It lies 0.45 of a size below the middles there. At the robots the joints between the slabs meet from 0.28. Choosing it per barn by where the cameras' pictures of it are most alike was worse: slats and slabs repeat, so at the robots it came out at 0.5 or 0.83 with one light or another, the last one whole slab off.
- Of the places that two cameras share right maps put 61 to 86% together, and ones made from shuffled, mirrored or turned places at most 36%.
- What stands up, such as a fence, lies flat on the map, away from the camera that shows it.

Tracks with different names are never joined, nor are two that were seen beside each other: in one picture for 10 seconds in all. A tracker often gives one individual two numbers for a moment, so less than that says little. Two that were joined and are then seen beside each other are parted, and the one that joined goes by its own names again.

### Names given

Whoever names an individual says a `Word`: a person in the web application, a place it came out of, or a reader that read its tag. A person's word stands above the others; of the others the last one stands. A word on one track holds for the individual's other tracks, and one that contradicts what they go by parts the track from them. A word can be withdrawn, by the place that sees it was wrong or by a newer one, and then everything that was kept under it goes too.

**Places.** The exit is one point in the picture, and the track first seen there whose outline comes over it is the individual the place says it let out. A point, not an area: on eight recorded hours at two robots, an area of a cow's size at the best spot named 64 of 83 and 61 of 75 cows right and 8 and none wrong, and a point 69 and 68 with 1 and none wrong, over a wider range of spots. A track that was first seen elsewhere is a passer-by, whatever it walks through. The place may speak seconds after the camera saw the individual leave, and an individual the place refuses twice within `departure.repeat_max` never left, so its name is withdrawn.

With `"auto"` the exit is found: the cell where tracks are first seen in at least half of the times the place let one out, and ten times as often then as otherwise, twice in a row. On the same hours it was found after 11 and 13 let-outs, and 60 of 72 and 58 of 60 of the cows after that were named right with 1 and none wrong, as many as with the best point marked by hand. With let-outs at random moments, 200 runs on each camera found no point; with a contrast of 5 and found once, up to 12 of 100 did. The last let-outs are also looked at alone, because a night in which the camera saw nobody come out once hid the exit for four hours of the next day.

**Readers.** The finder looks at a whole picture for words, and each word hangs on the individual whose outline its middle is nearest to, unless another is almost as near. A name counts when it matches the pattern, someone in the herd carries it and it was read alike on `reads_min` pictures. A camera that a reader reads keeps its pictures at full width for it, since a tag is a few pixels high in the shrunk ones: of 18 cows whose tag could be read on four recorded hours, a picture 1280 wide named 13 to 16, one of them wrong.

### Pictures kept

A track seen for 4 seconds, or gone sooner, is saved as a sighting with its four best pictures, which a person can name. An individual that comes by a name is followed for up to `visit.time_max` seconds, and a picture is kept under the name when the likeness model finds it under `alike_max` like every picture kept there. Another side, another light or another place teaches a model most, so nothing asks which side a picture shows, and a name whose looks are all kept keeps no more. The likeness model is a plain one: a model trained to recognise finds one individual's pictures alike, and so says little about how they differ.

A picture is judged by what of it others fill: no more than `visit.covered_max` of the box may lie inside others' outlines. By the boxes alone, a cow whose neighbour waited beside her for her whole visit kept no picture. And a tracker's number can move to a neighbour: a picture that looks more like another individual seen beside the track than like the track itself counts for nobody. After three of those in a row the number is taken to be on that neighbour, unless the neighbour is in the picture itself and looks like itself: two cows that lie side by side fill each other's boxes. Then the two change numbers: the number goes on as the neighbour, under its name, and the tracker often finds the first one again under the neighbour's. Who was seen beside the number since it moved was not beside the first. An event from before the move still finds who had the number then.

A sighting without a name is kept for half an hour after its individual was last seen, or as long as a recording shows it.

### Recognising

- **What the model sees.** The box with everything outside the outline grey, as its training pictures were, or with the model's own `letterbox`. Infrared pictures are brightened first, by one factor for the whole individual, so a black coat stays black. They are compared in grey, with a gallery of all named sightings in grey, and get a threshold of their own.
- **Adapted.** Pictures from one place share its floor, light and angle, which makes everyone there seem alike. The mean named sighting is taken off every picture, and the directions in which one individual varies from one occasion to the next are damped. This is learnt from the installation's own names, without training. On two public herds it brought wrong names from 100 to 46 and names from 25 to 33 % of the tracks.
- **Scored.** An individual's similarity is the mean of its two most similar named pictures, averaged over all pictures of the track and of those joined with it, less what the individual resembles everyone. The score takes a share of the runner-up's similarity off, so a track that resembles two individuals is named less readily.
- **The threshold** is the installation's own: a threshold copied from another herd is not safe. The named sightings of each occasion are asked against those of the others, as if they were new, with 40 % of the individuals withheld as strangers, and the threshold is the lowest score from which `precision` of the names are right. With 25 % withheld, unknown individuals got a name twice as often (6.3 and 5.4 % of their tracks against 3.2 and 2.7). A sighting that a person named with a Yes to the detector's own guess never asks: those are the easy ones, and with them 13 of 222 unknown tracks were named instead of 7. There is no threshold, and nobody is recognised, until two individuals are named on two occasions.
- **Decided together.** Those that are in one picture now, or were seen beside each other, are different individuals, so a name one of them has is out of the running for the others. That only ever takes a name away, so standing beside a known individual makes nobody likelier. The surest goes first. A name recognised before stays down to 0.04 below the threshold while it is still the likeliest, so it does not flicker.
- **Doubted.** A robot can hold another individual than it says. A sighting whose name came from a provider and that clearly looks like someone else is left out of the gallery, and one that would be recognised as someone else is listed in `seen.json` for a person to look at. A person's own word is never doubted.

A herd grows and names keep coming, so nothing waits for a new gallery: it is made on its own thread while the last one serves. The threshold of a large gallery takes minutes; it is set again after a person changed a name or when the named sightings grew by a tenth, and the last one, kept in `thresholds.json`, stands meanwhile and in the next run.

### Events

Delivery asks the `EventIdentifier` port who an event's tracks are, after verification and before the destinations, and waits for the latest names. A detector that follows nobody itself, such as one that finds a mounting as one box, gets an `InsideIdentifier` when another detector follows individuals on the same source: the event then carries those whose box was inside the event's on at least half of its pictures. Names are extra. When they cannot be given, for whatever reason, the event is delivered without them and with the reason in `individuals_error`.

### Files

The folder `individuals/` is the only thing the detector and the web application share about individuals. [`records.py`](src/aidetector/adapters/individuals/records.py) lists its files and who writes each: a person's changes are all in `names.json`, which only the web application writes, and the rest is the detector's. Files are written whole, beside the old one, and then put in its place. One that is not understood is made again, except `names.json`, which holds a person's work: it is left as it is, and the reason is logged and given with each event until it can be read.

A model key, the start of the model file's SHA-256, is part of the name of every file with embeddings. After a change of model the named sightings are embedded again from their pictures, so names survive it. The models are any ONNX files that keep to the contract in [`embedding.py`](src/aidetector/adapters/individuals/embedding.py).

## Configuration boundary

`config.json` accepts a single value or a list for sources, verifiers and exporters, and the boundary normalizes them once. Reading or checking configuration never rewrites the file. Defaults are deterministic and do not depend on hardware.

Configuration owns source syntax and the finite-or-live distinction through a pure classifier; file existence and camera availability are runtime concerns. URLs for sources, webhooks and health use strict Pydantic validation and keep the validated string as written, including credentials. Disk categories are single directory names, enforced by the same constraint in Python and in the generated schema, which preserves the `detections/<category>/<stage>/<timestamp>/` layout the web reader depends on. Secrets are excluded from reprs and logs.

## Resource ownership

- **Runtime** owns the workers and their stop signal. Each detector has a processing thread (inference and event assembly) and a delivery thread (cooldown, verification, exports) joined by a bounded queue, which applies backpressure instead of retaining image sequences. Bootstrap supplies JPEG (quality 85) window compression to keep open and queued events compact. Workers release a completed event before blocking for more work.
- **Bootstrap** owns one `StreamPool` per run. Every live subscription is registered before any capture opens; there is one capture thread per distinct source string. The pool closes before model teardown, also when startup fails part-way.
- **A `StreamSource`** is one detector's subscription, with its own sampling interval, width and bounded unread buffer. Subscribers that want the same width share one resized frame, and a camera's picture is resized outside the subscription's lock, so a detector's other cameras do not wait for it. A picture is shrunk by halving while it is at least twice as wide, which averages each four pixels, and by bilinear interpolation for what is left: averaging at any other ratio takes many times as long, and a camera whose pictures are handled slower than they arrive falls behind until its connection drops. Every frame is decoded, because later frames depend on it, but a frame is converted to a BGR picture only when a subscription will keep it: at camera resolutions that conversion costs more than decoding, so a camera whose detectors sample at an interval no longer converts the frames in between. With an interval, a detector's cameras are sampled at the same moments, the multiples of the interval, rather than an interval after each camera's own last sample, and a batch waits briefly (at most 0.1 s, and at most half the interval) for the cameras due at the moment the first sample was taken at, so they reach inference together; a camera that missed the moment before as well is not waited for, so one that is offline does not hold the others up. A slow detector drops its own oldest frames; it cannot block acquisition or consume another detector's frames. Sharing is by exact source string within one process. File readers stay independent because they advance with each detector's media time.
- **Inference**: bootstrap enters `inference_runtime` once per run, `open_detector` once per YOLO model and `open_finder` once per reader; both open their model with `open_model`. Each context releases what it opened, including after a failure during startup. A detector's YOLO adapter owns its tracking state, keeping one persistent tracker instance per source and running inference only on the active sources present in each batch rather than padding absent cameras with repeated frames. It names the tracker, Ultralytics Tracker, because individuals are recognised per track. That tracker tells neighbours apart by the detection model's own finest feature map, which a converted model returns only when it was converted to (`embed` in `export_settings`, for a model that tracks). It reckons in seconds, so each batch tells it the rate of each active source, from the times of that source's frames; a first frame or repeated timestamp counts as no time. It shows an object from the second or third frame it is seen in, so a single picture shows none. It names the SDK's suppression threshold, its number of boxes a picture and outlines at the model's size as well (`SDK_SETTINGS`, `MAX_DETECTIONS`), so that an Ultralytics upgrade changes no detection: with them, 8.4.239 gave the boxes, track numbers and confidences of 8.4.177 on a recorded clip. The tracker and these settings are named where the backend is built, since the SDK builds a second one when a prediction names other settings.
- **Health**: the adapter performs timed requests behind the `HealthMonitor` port and starts no thread of its own. Runtime runs it beside the workers and stops it when the last finite detector ends.

Shutdown attempts every registered stop before joining, so one failed stop cannot block the others, and each worker logs its own unexpected failure before it propagates. Expected live-source failures reconnect with an interruptible delay; invalid configuration and programming errors do not loop.

## Inference backends

Backend selection lives in the inference adapters; the domain and application never see it. The [individuals model](#individuals) is an ONNX model like any other here, so it alone also selects ONNX execution providers when every YOLO model is a checkpoint.

- **macOS**: without a configured ONNX provider, `.pt` checkpoints are exported once to Core ML, which the SDK runs on the processor and the Neural Engine. The model is FP16 with a fixed stride-aligned input shape per export, and the SDK passes a batch to Core ML as separate pictures. Startup loads the square `imgsz` package to validate the checkpoint and classes; when rectangular inference sees a non-square frame (such as 16:9 or 4:3), the adapter lazily prepares and caches a matching rectangular Core ML package (`core_ml_shape`) and releases the unused square predictor so widescreen cameras avoid wasting compute on letterbox padding. An ONNX model that ONNX Runtime runs on Core ML is compiled at its first start, which the log says, and kept in `models/prepared/core-ml/`, so a large one is not compiled again at every start. Only the copy for a model file's current contents and ONNX Runtime version is kept: it is gigabytes for a large model.
- **Prepared ONNX and Core ML models** (`prepared_models.py`): a `.pt` checkpoint is exported once into `models/prepared/`, keyed by checkpoint contents, task, export settings and library versions, and published atomically. ONNX exports are checked first. The original checkpoint is never modified, and a failed export publishes nothing.
- **Windows NVIDIA**: the web application's process manager prepares a separate CUDA Python environment and starts the same CLI in it (see [distribution](../distribution/README.md#windows-nvidia-runtime)). On compute capability 8.0+ it adds `--prefer-tensorrt`.
- **Jetson container**: the ARM64 image starts the CLI with `--prefer-tensorrt` too. Without a CUDA device the preference is dropped with a warning and detection runs on the processor.
- **TensorRT engines** (`prepared_engines.py`, `tensorrt_worker.py`): monitoring starts with a cached engine or with CUDA, and missing engines are built one at a time in the background by a short-lived helper process. A GPU that shares the computer's memory, as on a Jetson, has too little left beside the running detectors to build, so there missing engines are built before monitoring starts. The engine key includes checkpoint, settings, GPU, driver and runtime versions. When the queue finishes with at least one new engine, one `models_ready` status record asks the desktop to restart monitoring once. Predictors are never swapped in a running process. Only this automatic optimization may fall back to CUDA; an engine the user supplied may not.
  - A failed build, one past its thirty-minute deadline, or one cut off by a crash leaves CUDA running and is tried again at a monitoring start at least 24 hours later. No timer retries it while monitoring runs. Pause and quit cancel a build without that delay.
  - Each attempt keeps `models/prepared/tensorrt/<identity>/build.log`; `failure.txt` beside it holds the reason.
  - The builder's 2 GiB workspace is scratch space, not a limit on GPU memory: weights and the running detectors come on top, and a build slows inference while it runs.
- **Windows ML** (`windows_ml.py`): provider discovery and preparation run in a short-lived helper process, which keeps PyWinRT out of the inference process (a [documented conflict](https://ryzenai.docs.amd.com/en/latest/winml/troubleshooting.html) with TensorRT RTX registration). The helper has a 150-second deadline and resolves package-relative DLL names to existing absolute paths before its Windows package dependency graph closes. The inference process keeps each provider's DLL directory available until that provider is unregistered. Automatic selection prefers vendor GPUs, then built-in DirectML, then CPU devices. Experimental WebGPU is only prepared and used when explicitly requested. It skips unavailable downloaded providers while retaining built-in acceleration; CPU fallback carries a notice. An explicitly requested provider stays a visible failure. Before automatic selection includes built-in DirectML, a separate process runs a tiny matrix multiplication through the same provider/device API. A native crash, incorrect result or thirty-second timeout removes it from automatic selection with a notice; an explicit DirectML request fails visibly. This probe imports no PyWinRT. DirectML shares a session only with CPU, so a preferred vendor GPU or NPU leaves it out. DirectML sessions disable memory patterns and parallel execution as its runtime requires. Startup logs list built-in and selected providers separately.
- **Windows ML compiled models** (`compiled_models.py`): a vendor provider such as AMD's may compile a model at its first inference, for minutes, and again in every new process; monitoring would count that as a stalled detector and restart it. So when automatic selection picks a downloaded provider and built-in DirectML can run the same prepared model, monitoring starts on DirectML and a short-lived helper process compiles the model for the provider with ONNX Runtime's `ModelCompiler`. It then opens the result and requires every batch size up to the source count, on square, 4:3 and 16:9 pictures, to finish its first run within sixty seconds. A provider that compiles nothing is tested with the model as it is. A passed test publishes `models/prepared/compiled/<identity>/`, keyed by model contents, devices, provider libraries and runtime version, and sends one `models_ready` record, as TensorRT does. A failed or timed-out attempt, or a compiled model the inference process cannot open, leaves DirectML in use for 24 hours; `build.log` and `failure.txt` sit beside it. An explicitly configured provider runs directly.

## Desktop integration

The web application starts the detector and talks to it through four optional, separate channels. None of them reaches the domain.

- `--control-stdin`: a line `stop`, or EOF on the parent's pipe, requests the normal stop-and-drain path on every OS. Ordinary runs do not read stdin.
- `--status-json`: versioned records on stdout, prefixed `AIDETECTOR_STATUS `, carrying an event kind, a UTC time, a SHA-256 source key and the run-local identities of the rule (`detector-N`) and the destination (`disk-N`, `telegram-N`, `webhook-N`). They contain no camera address. `application/ports.py` defines the kinds and the source key; `adapters/operational_status.py` writes them, limiting the frequent ones (frames, inference, processing, offline, waiting for delivery) to one per source and rule per second. The web application derives readiness from these records and their freshness, never from log text or from the process having started.
- `--live-preview`: the size and boxes of the latest analyzed picture per rule, published only while someone is watching; see [live analyzed pictures](#live-analyzed-pictures).
- Reviews: the delivery use case gives each `EventResult` a UUID shared by all destinations. Disk stores it as `event_id`; Telegram puts it in the review buttons. Receiving reviews and writing them into `metadata.json` belongs to the web application.

Managed monitoring is continuous: the web application restarts the detector after any unexpected exit. A standalone CLI run finishes at EOF and reports its exit status.

Logs are for people and are a separate concern: the diagnostics adapter writes the console and a rotating `logs/detector.log`, redacts credentials in messages and tracebacks, and names cameras by the first 12 characters of the same source key.

### Live analyzed pictures

`--live-preview` is a file transport in the data folder shared with the web application. Managed launches enable it; a standalone run must opt in and share that folder. It creates no HTTP server and opens no extra camera connection; instead it spares the web application one. It assumes one detector publisher and one web process per data folder, as in managed installations and the supplied Compose file, and it is an operational view, not a recording or proof that recording and alerts succeeded.

`DetectionPipeline` calls its `PublishObservation` callback after successful inference and before event assembly, with the latest analyzed observation and, where its source kept that for a reader, the frame's picture as the camera gave it; snapshot rules publish theirs with empty boxes. With [individuals](#individuals), bootstrap sends the same observations to `TrackIdentifier` too. Publishing creates no event, changes no score and does not depend on recording or notification thresholds. Track IDs are optional, scoped to one tracking run, and identify nothing. The adapter owns one thread: the callback only replaces the pending observation of a source and rule while a viewer is active, and the thread writes at most eight times per second per pair, so a slow disk can neither block inference nor collect a frame history. It writes the size of the analyzed picture and its boxes, never pixels, beside the camera's own pictures (below).

Version 1 files are under `DATA_DIR/live`. They name a source by its source key, never by its address or credentials.

- `session.json`: `{version: 1, runId, updatedAt, pictures}`, with a unique ID per process run and the source keys of the cameras whose pictures it writes: the live cameras it captures. The publisher replaces this heartbeat once per second and removes it on orderly shutdown.
- `leases/<sourceKey>.json`: `{version: 1, expiresAt}`, in Unix seconds. The web process shares one lease between the viewers of a source, renews it every three seconds and removes it when the last viewer leaves; after a web crash it expires within twelve seconds. The detector ignores invalid or expired leases.
- `frames/<sourceKey>.detector-<ordinal>.json`: `{version: 1, runId, sourceKey, ruleId, publishedAt, image, boxes}`. `image` is `{width, height}`, the analyzed picture's size in pixels; a box has pixel coordinates `x1, y1, x2, y2`, a nullable `label`, `confidence`, `trackId` and `identity`, and an `outline`. `outline` lists `[x, y]` points around a tracked individual when the detector's model segments, within two pixels of the segmentation's, and is empty otherwise. `identity` is `{sighting, name, candidates}` once [individuals](#individuals) saved the track: `name` is set when it is recognised or was given a name, and `candidates` are up to three `{name, score}`, best first. Each record is written to a temporary sibling and atomically replaced, so size and boxes stay coherent.

- `pictures/<sourceKey>.jpg`: while a camera has a viewer, its newest picture as a JPEG, 960 pixels wide, at most eight a second. The `StreamPool` converts a frame for it besides the detectors' samples and shrinks it on the camera's thread; the publishing thread encodes and replaces it. On Windows a replacement the web application is reading at that moment is skipped.

Each rule and source pair keeps one record. A starting publisher removes the previous run's records and its known temporary files. A failed preview write is logged apart from event processing and does not stop other rules from publishing.

The web server accepts a frame only from the current session and for the matching source and rule. A session is unavailable after six seconds without a heartbeat, and a frame after the larger of fifteen seconds or three inference intervals plus five seconds, counted from publication because file footage may carry historical timestamps. `GET /cameras/live?camera=<camera-id>`, with the parameter repeated per camera, streams same-origin server-sent events over one connection for all visible cameras ([shared contracts](../web/src/lib/live-preview.ts)):

- `frame`: the version 1 record with the camera ID, the rule's current label and optional preset. Boxes scale from the record's image size onto the independently playing video, letterboxing included, so a moving object can leave its box between inferences.
- `status`: a camera and rule without a current result, whose boxes are cleared; `{}` clears every box when the stream fails. An empty detection result also clears that rule's boxes.
- `heartbeat`: `{}` when nothing changed, so the browser can tell an unchanged result from a stalled connection.

A changed run ID closes the stream, so a reconnection resolves current settings and labels. A slow consumer skips intermediate records instead of queuing them.

`GET /cameras/pictures` gives a camera's pictures from `pictures/` while a fresh session lists its source key, so the camera has one connection: some cameras allow no second stream. Otherwise, or when the detector stops, the web application connects to the camera itself with FFmpeg, and goes back to the detector's pictures, closing its own connection, once the session lists the camera again. With the detector's pictures, twenty seconds without a first picture or eight without a next end the stream, as FFmpeg's do.
