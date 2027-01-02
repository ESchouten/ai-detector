# Detector architecture

The detector watches video sources, groups object observations into events, checks events locally and optionally with a vision language model, and archives or delivers the result. Its [server](#the-server), another process of the same program, keeps the settings, starts and watches the detector and answers the app.

It is a small hexagonal application. Event decisions are isolated from I/O, and dependencies point inward, following the [Clean Architecture dependency rule](https://blog.cleancoder.com/uncle-bob/2012/08/13/the-clean-architecture.html). Application use cases (`DetectionPipeline.process`, `EventDelivery.deliver`) define the ports they need in `application/ports.py`; adapters implement them; bootstrap constructs everything explicitly. There is no injection framework and no interface per class: a protocol exists where there is a real I/O boundary, and event rules are ordinary functions and dataclasses.

## Dependency direction

```text
cli -> server (its own process: no models)
cli -> bootstrap -> runtime + concrete adapters
                       |            |
                       |            v
                       |       individuals
                       |            |
                       v            v
                  application    contract
                       |            |
                       +-> domain <-+
```

| Package | Owns |
| --- | --- |
| `domain` | Frozen observation and event records, confidence rules, event windows, cooldown, verification outcomes. No I/O; time comes from the caller. |
| `application` | The order of inference, event assembly, verification and export, through narrow protocols. |
| `contract` | What the detector and the server tell each other, apart from the settings: every shared file and message, defined once. |
| `individuals` | Who is who: the tracks of all cameras, which of them show the same [individual](#individuals), and what each is called. No pictures, files, models or threads; time comes from the caller. |
| `adapters` | Video input, YOLO, DINO, VLM requests, the pictures and files of individuals, image and video encoding, event files, HTTP and Telegram, health pings, platform inference setup. |
| `configuration` | Pydantic input models, normalization, file loading and schema production. Models do not inspect hardware or read files at import. |
| `runtime` | Execution and supervision: one aggregation owner and one ordered delivery worker per detector, plus the optional health monitor. |
| `bootstrap` | Turning validated configuration into policies and concrete integrations, and their cleanup scopes. |
| `following` | The part of that for [individuals](#individuals): their models and register, the places and readers that name them, and which detector follows them on each camera. |
| `server` | `aidetector --serve`: the settings, presets, the detector process, live pictures, recordings, pairing and the API the app uses. It imports no inference library. |
| `cli` | Arguments, logging scope, configuration errors, signals and exit status. Importing it is safe. |

`EventAssembler` and `Cooldown` hold deterministic state, so the domain is not stateless; it still performs no I/O. Image fields are annotated `NDArray[np.uint8]` under `TYPE_CHECKING`: the domain keeps useful types without loading NumPy or touching pixels. That annotation in `domain.models` is the only third-party dependency the core is allowed. To avoid keeping gigabytes of raw frames in an open window without importing a codec, `EventAssembler` accepts an optional callback that starts to compress a picture: it keeps only the current highest-scoring observation raw, and of the others what gives their compressed bytes.

Adapters are grouped by responsibility:

```text
adapters/
├── exporters/     disk, metadata, telegram, webhook
├── sources/       files, streams, the picture of a fisheye
├── inference/     model assets, ONNX providers, YOLO, prepared models and engines
├── individuals/   following individuals: pictures, models, readers of tags, files, the map of a floor
├── media/         images, video, event attachments
├── files.py       files that are replaced whole
├── health.py      periodic pings, supervised by runtime
├── pipe.py, live_view.py   the connection with the server
├── diagnostics.py log formatting, redaction, rotation, configuration summaries
├── http.py        transport shared by exporters and health
├── dino.py, vlm.py   the local and the AI check of an event, and the check of a connection
├── ai.py          questions to an AI model, and its answers
└── embedding.py   running an ONNX image model
```

Exporters, sources, inference and individuals never import one another, directly or indirectly; bootstrap connects them through application ports. Media and HTTP are shared. What is said of an event, by `metadata.json` and a webhook alike, is made in one place, `exporters/metadata.py`. Package initializers do not re-export their children: import the module that owns an operation.

[`.importlinter`](.importlinter) declares the layers, the forbidden imports, adapter-group independence and acyclic siblings, including imports inside functions and type-checking-only imports. Two test files add what the contracts cannot see. `tests/test_architecture.py` checks that every source file is in the import graph; a folder without `__init__.py` would otherwise escape the rules. `tests/test_import_safety.py` imports the core in a child process and fails if that reads configuration, writes files, opens sockets, starts threads or processes, or loads an inference library, and checks that bootstrap, which imports the adapters, loads neither PyTorch, Ultralytics nor ONNX Runtime. These checks establish structure, not that every responsibility is well placed.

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
    Delivery --> Identifier["EventIdentifier<br/>Optional: Following"]
    Delivery --> Destinations["Destination<br/>Exporter and ExportPolicy"]
    Delivery --> Cooldown["Cooldown"]
```

Tests mirror the `domain`, `application`, `individuals` and `adapters` packages.

| Change | Implementation | Tests to start with |
| --- | --- | --- |
| Configuration fields or schema | [configuration](src/aidetector/configuration/), [schema generation](src/aidetector/schema.py) | [configuration](tests/test_configuration.py), [schemas](tests/test_schemas.py) |
| A file or message shared with the server | [contract](src/aidetector/contract/), then [regenerate the schemas](../config/README.md#who-owns-which-file) | [schemas](tests/test_schemas.py) |
| What the app can ask and change | [server API](src/aidetector/server/api/), then [regenerate the schemas](../config/README.md#who-owns-which-file) and follow `api.schema.json` in the [app's types](../app/ARCHITECTURE.md#tests) | [API](tests/server/test_api.py), the test of the part it is about, and [setup to an alert](tests/e2e/test_cow_catcher.py) |
| Settings, presets, or what version 1.0 saved | [settings](src/aidetector/server/settings/) | [settings](tests/server/test_settings.py), [detectors](tests/server/test_detectors.py), [presets](tests/server/test_presets.py), [version 1.0](tests/server/test_version_1_0.py) |
| Finding cameras, or following one that moved | [cameras](src/aidetector/server/cameras/) | [cameras](tests/server/test_cameras.py) |
| Event timing | [event assembler](src/aidetector/domain/events.py) | [events](tests/domain/test_events.py) |
| Confidence, cooldown, or domain records | [policy](src/aidetector/domain/policy.py), [models](src/aidetector/domain/models.py) | [policy](tests/domain/test_policy.py), [events and records](tests/domain/test_events.py) |
| Inference/verification sequencing or delivery policy | [pipeline](src/aidetector/application/pipeline.py), [delivery](src/aidetector/application/delivery.py), [ports](src/aidetector/application/ports.py) | [pipeline](tests/application/test_pipeline.py), [delivery](tests/application/test_delivery.py) |
| Startup, shutdown, or worker supervision | [CLI](src/aidetector/cli.py), [bootstrap](src/aidetector/bootstrap.py), [runtime](src/aidetector/runtime.py) | [CLI](tests/test_cli.py), [runtime](tests/test_runtime.py) |
| Managed process recovery | [CLI exit codes](src/aidetector/cli.py), [supervisor](src/aidetector/server/monitoring/supervisor.py) | [CLI](tests/test_cli.py), [supervisor](tests/server/test_supervisor.py) |
| Support logs, safe configuration summaries, or log retention | [diagnostics](src/aidetector/adapters/diagnostics.py) | [diagnostics](tests/adapters/test_diagnostics.py), [CLI](tests/test_cli.py), [runtime](tests/test_runtime.py) |
| What the detector and the server tell each other while it runs | [messages](src/aidetector/contract/messages.py), [pipe](src/aidetector/adapters/pipe.py) | [pipe](tests/adapters/test_pipe.py), [CLI](tests/test_cli.py), [shared capture](tests/adapters/sources/test_shared_streams.py) |
| Live pictures and boxes | [live view](src/aidetector/adapters/live_view.py), [pipeline](src/aidetector/application/pipeline.py) | [live view](tests/adapters/test_live_view.py), [pipeline observations](tests/application/test_pipeline.py), [the server's side](tests/server/test_live.py) |
| Camera sharing or file sampling | [streams](src/aidetector/adapters/sources/streams.py), [files](src/aidetector/adapters/sources/files.py) | [shared streams](tests/adapters/sources/test_shared_streams.py), [sources and file sampling](tests/adapters/sources/test_sources.py) |
| The picture of a fisheye | [fisheye](src/aidetector/adapters/sources/fisheye.py) | [fisheye](tests/adapters/sources/test_fisheye.py) |
| What runs the models: PyTorch, ONNX Runtime or Core ML | [runtime](src/aidetector/adapters/inference/runtime.py), [ONNX Runtime and its providers](src/aidetector/adapters/inference/onnx.py) | [providers](tests/adapters/inference/test_onnx.py), [model loading](tests/adapters/inference/test_model_loading.py) |
| YOLO, or the file of a model | [YOLO](src/aidetector/adapters/inference/yolo.py), [opening a model](src/aidetector/adapters/inference/loading.py), [model files](src/aidetector/adapters/inference/model_assets.py) | [YOLO](tests/adapters/inference/test_yolo.py), [model loading](tests/adapters/inference/test_model_loading.py), [model files](tests/adapters/inference/test_model_assets.py) |
| What a box must hold to count | [contents](src/aidetector/adapters/inference/contents.py) | [contents](tests/adapters/inference/test_contents.py) |
| Inference timing logs | [YOLO adapter](src/aidetector/adapters/inference/yolo.py), [streams](src/aidetector/adapters/sources/streams.py), [measurement guide](PERFORMANCE.md) | [timing summary](tests/adapters/inference/test_yolo.py), [shared resize](tests/adapters/sources/test_shared_streams.py) |
| Work in a process of its own | [helper](src/aidetector/adapters/inference/helper.py) | [helper](tests/adapters/inference/test_helper.py) |
| Windows ML startup or provider downloads | [Windows ML](src/aidetector/adapters/inference/windows_ml.py), [probe of DirectML](src/aidetector/adapters/inference/provider_probe.py) | [Windows ML](tests/adapters/inference/test_windows_ml.py), [probe](tests/adapters/inference/test_provider_probe.py), [providers](tests/adapters/inference/test_onnx.py) |
| Downloaded Windows CUDA runtime | [distribution staging](../distribution/nvidia_runtime.py), [preparation](src/aidetector/server/monitoring/nvidia.py) | [payload, dependency checks and Windows installation](../distribution/test_nvidia_runtime.py), [preparation](tests/server/test_nvidia.py) |
| Models made for this computer | [where they are kept and when they are made](src/aidetector/adapters/inference/prepared_models.py), [conversion](src/aidetector/adapters/inference/conversion.py), [half precision](src/aidetector/adapters/inference/half_precision.py) | [prepared models](tests/adapters/inference/test_prepared_models.py), [conversion](tests/adapters/inference/test_conversion.py), [half precision](tests/adapters/inference/test_half_precision.py), [real SDK export](tests/integration/test_model_export.py) |
| TensorRT engines | [engines](src/aidetector/adapters/inference/tensorrt.py), [preparation](src/aidetector/server/monitoring/nvidia.py) | [engines](tests/adapters/inference/test_tensorrt.py), [installation](tests/server/test_nvidia.py), [planned restart and shutdown](tests/server/test_supervisor.py) |
| Windows ML compiled models | [compilation and test](src/aidetector/adapters/inference/compiled_models.py) | [helper](tests/adapters/inference/test_compiled_models.py), [DirectML until compiled](tests/adapters/inference/test_onnx.py) |
| Cropping, annotations, or encoded media | [media adapters](src/aidetector/adapters/media/) | [media](tests/adapters/media/test_media.py) |
| What is opened to follow individuals, and on which cameras | [following](src/aidetector/following.py) | [following](tests/test_following.py), [sources](tests/adapters/sources/test_sources.py), [YOLO](tests/adapters/inference/test_yolo.py) |
| Which tracks show the same individual, and what it is called | [scene](src/aidetector/individuals/scene.py), [tracks](src/aidetector/individuals/tracks.py), [naming](src/aidetector/individuals/naming.py) | [scene](tests/individuals/test_scene.py), [follower](tests/adapters/individuals/test_follower.py), [names given](tests/adapters/individuals/test_words.py) |
| Which pictures of an individual are taken and kept | [follower](src/aidetector/adapters/individuals/follower.py), [collecting](src/aidetector/adapters/individuals/collecting.py), [crops](src/aidetector/adapters/individuals/crops.py) | [follower](tests/adapters/individuals/test_follower.py), [names given](tests/adapters/individuals/test_words.py) |
| The folder of a kind of individual | [register](src/aidetector/adapters/individuals/register.py), [sightings](src/aidetector/adapters/individuals/sightings.py), [notes](src/aidetector/adapters/individuals/notes.py) | [register](tests/adapters/individuals/test_register.py), [sightings](tests/adapters/individuals/test_sightings.py), [notes](tests/adapters/individuals/test_notes.py) |
| Names from a place | [places](src/aidetector/individuals/places.py), [exits](src/aidetector/individuals/exits.py), [outside systems](src/aidetector/adapters/individuals/outside.py) | [places](tests/individuals/test_places.py), [exits](tests/individuals/test_exits.py), [outside systems](tests/adapters/individuals/test_outside.py) |
| Names read from the picture | [reading](src/aidetector/adapters/individuals/reading.py), [readers](src/aidetector/adapters/individuals/readers.py) | [reading](tests/adapters/individuals/test_reading.py), [readers](tests/adapters/individuals/test_readers.py) |
| Recognising individuals or the naming threshold | [scoring](src/aidetector/individuals/scoring.py), [calibration](src/aidetector/individuals/calibration.py), [outliers](src/aidetector/individuals/outliers.py), [galleries](src/aidetector/adapters/individuals/galleries.py) | [scoring](tests/individuals/test_scoring.py), [calibration](tests/individuals/test_calibration.py), [outliers](tests/individuals/test_outliers.py), [galleries](tests/adapters/individuals/test_galleries.py) |
| Following individuals from camera to camera | [floors](src/aidetector/individuals/floors.py) | [floors](tests/individuals/test_floors.py) |
| The map of a floor that cameras share | [maps](src/aidetector/adapters/individuals/maps.py), [views](src/aidetector/individuals/views.py), [the map in the app](../app/composeApp/src/commonMain/kotlin/com/eschouten/aidetector/ui/FloorMap.kt) | [maps](tests/adapters/individuals/test_maps.py), [views](tests/individuals/test_views.py) |
| Local event checks: trained model and reviews | [DINO adapter](src/aidetector/adapters/dino.py), [embedding model](src/aidetector/adapters/embedding.py) | [DINO](tests/adapters/test_dino.py), [embedding model](tests/adapters/test_embedding.py) |
| VLM responses, fallback or connection check | [VLM adapter](src/aidetector/adapters/vlm.py), [requests and answers](src/aidetector/adapters/ai.py) | [VLM validation and connection check](tests/adapters/test_vlm.py), [requests and answers](tests/adapters/test_ai.py) |
| What is said of an event, and its archive | [metadata](src/aidetector/adapters/exporters/metadata.py), [disk](src/aidetector/adapters/exporters/disk.py), [recording](src/aidetector/contract/recordings.py) | [disk](tests/adapters/exporters/test_disk.py), [reference flow](tests/test_reference_flow.py), [schemas](tests/test_schemas.py) |
| Telegram, webhooks, or health requests | [Telegram](src/aidetector/adapters/exporters/telegram.py), [webhook](src/aidetector/adapters/exporters/webhook.py), [health](src/aidetector/adapters/health.py) | [exporters and HTTP](tests/adapters/exporters/test_exporters.py), [health](tests/adapters/test_health.py) |

## Vocabulary

The detector has one model: turn footage from a source into a completed event, obtain its verification outcome, and apply cooldown and export policies. Domain, application and adapters are layers of that one model, not separate bounded contexts. There is no repository, aggregate base class or event bus, because nothing here needs one.

| Term | Meaning |
| --- | --- |
| Camera | A camera of the configuration, or a file in its place, known by its ID. Event windows, cooldowns, recordings and names are kept per camera; its address is known only to what opens it. |
| `Frame` | An acquired image and its source timestamp, before inference. |
| `Observation` | A frame with matching class scores and optional display boxes. It may be an unscored context frame. |
| Qualifying observation | An observation with a nonempty confidence map after class thresholds. Only these count toward `frames_min`. |
| `BoundingBox` | Image coordinates with an optional label, score and tracker ID. A cropped image is a media result, produced by an adapter. |
| Event window | The assembler's mutable, per-camera collection while an event is active. |
| `DetectionEvent` | A completed, nonempty sequence of observations from one camera in source-time order. Its best observation has the highest score; ties keep the first. |
| `ValidationResult` | Approved, rejected, unvalidated (no verifier) or failed (verifiers could not answer). |
| `EventResult` | An event, the detector it is of, its verification outcome, its ID and, when individuals are recognised, its `Identification`. Delivery outcomes belong to the application's `DeliveryReport`. |
| Sighting | One track's best pictures, kept so a person can name them. |
| `Individual` | A tracked object of an event with the named individuals it resembles most; recognised when the best clears the installation's own threshold. |
| Cooldown | The interval since a class's best eligible observation in an accepted event, per camera and class within one detector. |

How the main records relate, with a selection of their fields:

```mermaid
classDiagram
    direction TB

    class EventResult
    class DetectionEvent {
        str camera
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

The archive is a public projection for the server. `EventMetadata` keeps its field names (`detections` is the number of observations including context; `crop` is the best observation's enclosing box) so that internal names can improve without migrating archives.

## Event rules

The order of processing inside one run. Arrows are data and decisions, not imports between modules; an event without class scores has no class cooldown.

```mermaid
flowchart TB
    Camera["Live camera"] --> Pool["StreamPool<br/>One capture per camera"]
    Pool --> Subscription["StreamSource<br/>Own sampling, size and buffer"]
    Pool --> Other["Another detector's subscription"]
    File["Video file or image"] --> FileSource["FileSource<br/>Own reader with media time"]

    subgraph Worker["Per detector configuration"]
        subgraph Pipeline["DetectionPipeline"]
            Mode{"YOLO configured?"}
            Inference["YoloDetector"]
            Events["EventAssembler<br/>Context, minimum matches and time window"]
            Snapshot["Latest frame per camera<br/>Unscored event at once"]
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
- State never crosses cameras. Finite files use media time, so grouping does not depend on machine speed, and each file's EOF closes its own event. Live sources use capture time. `SourceBatch.advance_to` lets an idle live source expire its window; finite sources omit it.
- Without a YOLO model the pipeline emits one unscored event per source batch, holding its latest frame.
- `frames_min`, `frames_interval`, `time_max` and `timeout` take one value or a value per class, as `cooldown` does; a class a map leaves out has the default, and an unknown class stops the detector at startup. Classes whose values differ make events of their own, each with its own window: a slow class such as `tail_up` then does not hold a fast one back. Each such event keeps only its own classes' scores and boxes; frames without them are its context and trailing frames. With a `frames_interval`, the assembler keeps the newest qualifying picture of each stretch of that many seconds, so an event of many minutes holds few pictures however often the detector looks.
- The [cooldown](README.md#detection-and-events) is checked before verification, on the delivery worker, so two events cannot both pass. Bootstrap gives the assembler and the cooldown the same minimum of frames, which unscored snapshot events bypass. Which classes an event consumes it for is decided against the previous timers, before any is updated, and of equally sure observations the first counts.
- Consuming cooldown, a destination's eligibility and a successful delivery are three separate decisions. A failed exporter does not undo acceptance, which keeps the alert cadence when a destination is down.
- `Told` keeps, per destination that alerts, which step of which known individual it was told of, and when. It decides after the individuals are known and before the export, so the camera's cooldown and the recordings do not depend on it. Its rule leans to alerting: an event is quiet only when what is news in it is in fewer pictures than an event needs, and an individual only becomes quiet by a delivered event whose sign was on it alone in half of the pictures or more. So a second calving beside a known one alerts as soon as it would be an event by itself.

### The picture of a fisheye

A fisheye that looks straight down shows everything around it as a disc on black. `FromAbove` recognises such a camera by the edge of that disc and lays its picture out flat, before anything else gets the frame, so detection, the live view, recordings and the individuals know it as any other camera that hangs above the floor. What is straight there is straight in the picture, and everything on the floor is as large everywhere, so it is a map by itself, and the floors that two cameras share are found and drawn as with ordinary ones. It shows 130 degrees, which held 79% of the cows on 36 pictures of three such cameras in a public barn; cows at its sides are drawn out 2.4 times, at 140 degrees it would be 2.9, and what is outside is left to the next camera.

A camera that hangs in the dark is recognised once there is light, and stays so in the dark after that. What a camera lights with its own lamp is round on black too, but fades towards its edge where a disc ends at once. On 1,040 pictures of such cameras in public barns, half of them at half the light, it was recognised in 1,036; none of 924 pictures of other cameras was taken for one, and 29 of 1,344 that were darkened around a spot of light, where a disc had been seen in 435. Such a mistake lasts until three looks, ten seconds apart, have shown a light picture without a disc: with half of what is not black at 60 or more, a real one was recognised in all of 803 pictures. A fisheye on a wall cannot be told from one that looks down, and gets a picture that is of no use. Until detection has read a camera, the application shows its picture as the camera gives it, so an area is drawn on the right one only after that. When no subscriber asks for the unscaled picture, `StreamPool` lays the fisheye out directly at the widest size any subscriber needs (at least live view's width when previews are enabled).

### Following some classes alongside events

When `yolo.tracking` is a class map, the YOLO adapter calls `predict` once for the active sources. `ClassTracker` then gives those of the classes set to `true` a track ID, with an Ultralytics Tracker of its own for each source. The SDK's `track` returns only what it follows, which would hold back the classes that start events. The IDs come by the position of a detection, so masks stay with their boxes. This mode tells neighbours apart by their boxes alone and omits the tracker's feature-map export. With `"tracking": true`, every class goes through the Ultralytics Tracker described under resource ownership.

`DetectionPipeline` publishes the complete observation to live view and the identity follower. Before event assembly it removes the followed classes from scores and boxes, including context. This keeps tracks out of event crops, cooldowns and delivery. Who was in an event is told by [where the tracks were](#events), so a large event box carries the individuals inside it, and a small one is of the only individual whose box it lies in. An animal nearby gives it no name.

### What a box must hold

With `yolo.contains`, `ContentsDetector` stands between `YoloDetector` and the pipeline as an `ObjectDetector` of its own, so tracking, live view and events only get the boxes that count. It decides per picture: an event then has `frames_min` pictures that each hold enough, and its best picture is one of them. Its model is opened, converted and prepared like the detector's own. A detector does not start without it, because its `confidence` was chosen with the second model behind it. The model is not shared with a detector that follows individuals with the same file, because each detector runs in a thread of its own.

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

The optional `DinoValidator` runs in the delivery worker after the event passes the frame and cooldown rules. Bootstrap shares one embedding session per model and size across detectors and the identity picture selector—on TensorRT when prepared on an NVIDIA card, or on the processor without a CPU memory arena otherwise. Local checks consume ordinary event boxes, so they work with the separate detector presets and with a combined detector whose `tracking` map follows the individuals.

The adapter samples the strongest observation of every class in the event and the first and last with a box, adding a middle observation when those are fewer than three, and judges every box that counts towards the event in them; boxes that are only drawn on the pictures in between are left out. Each crop has the model's margin on each side (its metadata's `margin`, 35% without it), clipped to the image. One run of the model gives every crop's embedding and, for a model with `names`, the probability of each class.

A model with `names` was trained on the detector's own classes and judges by itself. Bootstrap gives the validator the classes the detector raises events for; of those, the ones the model names and the configuration gives a `confidence` are judged. A box counts as real when any judged class reaches its confidence, so a real sign the detector took for another class still counts, while a class this detector does not alert on never does. A box of a class that is not judged has no scores and is never held against the event. The embedding model checks the contract when it opens: outputs called `embedding` and `scores`, one probability from 0 to 1 per name.

The camera's reviews are compared only when every sampled observation has a single box. References use the archived box and unannotated `clean.jpg`. From the 512 most recent recordings in the folders the event is archived in (its disk exporters' `directory`, or its class without one), at most 32 distinct earlier events per side are selected by camera ID and human `review`, whatever their class: a camera's false alarms repeat under different classes, and real events are too rare per class. The archive is checked again for edits on each event. Each worker caches up to 512 vectors by event ID and releases the images. Automated verdicts never supply labels. Each side scores the mean cosine similarity of its three nearest examples (or all available if fewer).

The adapter constructs a `DinoRule` from the model key and settings and supplies one `DinoSample` per box to the domain function `score_dino`, which decides. Reviews go first when every box was compared and all favour the same side at the configured similarity and margin. Otherwise the model decides: real as soon as one box is, false when every box was judged and none is. `DinoReview` records the advice, its `source` and every sample separately from the delivery decision. A likely false alarm is rejected only with `mode` `"filter"` and at least three distinct timestamps. Ambiguous detections, boxes that cannot be judged, insufficient references and expected local errors leave the event eligible for delivery.

The four verification outcomes stay distinct everywhere. A configured VLM verifier that fails must never turn into an ordinary unvalidated notification; disk may archive such an event under `unvalidated` with the error recorded. The disk adapter, not the domain, maps outcomes onto the public `approved`, `rejected` and `unvalidated` folders.

A question of `vlm` is asked only when it names a connection, one of `ai_connections`. A connection without a key is an unauthenticated service, and keys in the environment are never looked up.

Fallback is finite and specific. Provider errors and invalid answers move to the next model; a media encoding failure skips that verifier entry so another strategy can run; exhausting all entries is failed verification. A valid negative answer is final. The answer model has one Boolean field, `detected`, and is both the schema sent to the provider and the validator of its reply.

`EventDelivery` applies each destination's `ExportPolicy` before calling its exporter, so calling an adapter directly would bypass confidence and rejection filtering. Destinations are attempted independently, one after the other: the phone alarm and the phones that have the app first, because neither waits for a whole video, then the recording, Telegram and webhooks. Expected failures are recorded; an unexpected one stops the worker after the others have been attempted.

Media is encoded once per requested variant and shared between destinations; the cache weakly references its event and is dropped with it. Video decodes JPEG-compressed window frames one at a time and pipes each to FFmpeg as it is prepared, so a second clip is neither held in memory nor written to disk; an attempt to fit a size limit prepares the frames again. Disk events get unique directories and become visible only when media and metadata are complete; strategy `"ALL"` writes already-compressed frame JPEGs directly. Raw pixels are never modified by overlays.

Annotated media are drawn by `annotation.py`, the same for the picture, the cut-out and the video, and as the app draws them over a live picture. A detection is a box in one colour with a thin dark line around it and what was found, with the confidence, joined to it underneath, or above it at the bottom of the picture. A video keeps a box through a gap of at most 1.5 seconds when the same object was found in the same place before and after it, without the confidence, since none above the limit was measured there. An individual has no box: a tag with its name lies beside it, with a line to a dot on its back, so that one can still see who it is. It is yellow with a check mark behind the name when it is recognised, and white with a question mark when it only resembles the names shown, up to three, likeliest first. It goes above, right, left or below, where it covers the least of anybody, and in a video it stays on its side unless another one is clearly better. Tags make way for each other, since who is mounted is in the same place as who mounts it. Sizes follow the width of what is delivered, so a cut-out's labels are as large as a whole picture's, and a name whose individual's middle lies outside a cut-out is left out. Lines are filled rectangles, since OpenCV draws a thick line wider than asked; text is drawn with Pillow in the bundled Sofia Sans (`SofiaSansCondensed-ExtraBold.ttf`, SIL Open Font License), which has Latin, Greek and Cyrillic letters.

## Individuals

`individuals` in `config.json` has a part for each kind of individual that is followed, such as `cow`: the classes whose tracked objects are of that kind, and how to tell them apart. A kind has its own models and folder and one `Follower` for all cameras, and a name is always a name of a kind: number 412 of one is nobody of another. A kind needs a detector that tracks those classes with a segmentation model: an individual is named per track, not per picture, and its outline keeps neighbours in its box out of its pictures. Nothing about a species is built in. Every number that depends on one is a required setting, which an identity preset states.

Individuals belong to the installation, not to a detector: they are followed on every camera that such a detector watches, and go from one to the next whichever detector watches it. Where several do, the first in the settings follows them, since the numbers of two trackers say nothing to each other. Every detector's events on that camera say who was in them, also of a detector that follows nobody.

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

Deciding is kept apart from doing. The package `individuals` only decides: it is told what was seen, how that looks to a model and when, and so can be tried with a few made-up tracks.

| Module of `individuals/` | Owns |
| --- | --- |
| `scene.py` | `Scene`: the tracks of all cameras together, and what everything that is seen or said of them changes. |
| `tracks.py`, `names.py` | A track, the individual it shows (`Someone`), when two tracks show the same one, and what someone said it is called (`Word`). |
| `naming.py` | Who the individuals on one camera are, decided together. |
| `scoring.py`, `calibration.py`, `outliers.py` | How alike two are, from which score on it is a name, and which given names the pictures contradict. |
| `places.py`, `exits.py` | Names from a place such as a milking robot, and finding where it lets individuals out. |
| `floors.py`, `views.py` | The floor two cameras share and who is who on it, and how each camera hangs above it. |

What takes pictures, models, files and threads is around it:

| Module of `adapters/individuals/` | Owns |
| --- | --- |
| `follower.py` | `Follower`: what every observation sets in motion, and who the tracks of a live picture or an event are. |
| `crops.py`, `collecting.py` | Cutting an individual out, and which of its pictures are saved and kept. |
| `register.py` | `Register`: what a kind's sightings are called and which are kept, in the folder shared with the server. |
| `sightings.py`, `notes.py`, `folder.py`, `records.py` | The files in it: the saved sightings, what is written of how it goes, and what the detector keeps there for itself. |
| `galleries.py` | What tracks are compared with, kept up to date. |
| `readers.py`, `reading.py` | Names read from the picture, such as the number on an ear tag. |
| `outside.py` | What the server passes on from the systems that know who is at a place. |
| `maps.py` | The shared floor from above, for the app to show who is where. |
| `work.py` | Threads for work that detection does not wait for. |

### Tracks and individuals

A tracker gives an individual another number when it loses it for a moment, and every camera has its own tracker. So what is known belongs to the individual (`Someone`), and all tracks that show it share it: its names, its sightings, its pictures' likeness to everyone and whom it was seen beside. Tracks are joined in two ways.

- **On one camera**, a new track goes on where another was lost: first seen soon after (`visit.lost_max`) and near (`visit.lost_distance_max`), outside every place's exit, and alike (`visit.lost_same_min`), clearly more so than any other track it may be. On a recorded hour the same cow came back 0.64 to 0.74 alike and another cow stood at 0.48 and 0.54, so 0.6 is asked. On four recorded hours at two robots, 30 seconds instead of 4 joined 733 tracks instead of 171, but no more let-outs were named and 12% less time carried a name. Without a model that recognises tracks are not joined this way: the likeness model finds different individuals 0.63 and 0.77 alike.
- **Between two cameras**, two tracks are at the same places at the same time, on a floor both cameras see, and look alike. Every place where they are together, or are not, is a vote for or against, and so is how alike they look; they are joined from `floor.sure_min` on, when they are as much surer of each other than of anyone else. Many cows rest for an hour, so a place where two rest together counts again each minute, three times, and most of what is known comes from where they went.

Nobody marks the floor two cameras share. The middles of the boxes of individuals about as high lie on one plane, so a homography maps them from one picture to the other. It is found from the tracks that were seen at the same time and look most like each other, each the other's best, after taking off what all tracks of a camera have in common: its light and its angle. Many of those are the same individual, and the right map puts them in one place, wherever they were. Maps are drawn from such pairs, and the best must put 10 of the 30 clearest pairs together, at places of which five are apart from each other: some map fits any four. A map does not count where it shows the floor as in a mirror, which two cameras above one floor never do, or makes a box more than three times as large or small as the other camera shows it, which they do only on a far strip, if at all. Distances are in sizes of a box, because a step far from a camera is a small one in its picture. The maps are kept in `floors.json`. One that is known stays when no better is found, since at night there may be too few to find it by, unless it puts fewer than 3 of the 30 clearest pairs together: then a camera was moved. On the recordings below a right map never had fewer than 5, and one of two other cameras mostly none. Without a model that recognises no floor is found.

- In three hours of the public MmCows barn, whose cows mostly lie or stand, all six pairs of its four cameras found their floor, after 30 to 110 minutes, with a model that never saw those cows. By the labels 109 of the links that followed were right and 4 wrong. With 0.6 instead of 0.5 for `floor.near_max` it was 142 and 12.
- Most wrong links are of one the other camera did not see, with another nearly where it should be. So a place says nothing where someone about as near has no own place in the other picture. Without that rule it was 147 and 18. A model that was trained on these cows made 186 right links and 4 wrong ones.
- Two real cameras at two robots, which share only a far strip, found it after 61 minutes; 46 links in four hours were right and 1 wrong.
- Of eight cameras in one barn, in four hours of their small streams, four pairs found a floor, all of them rightly: one map of three cameras and one of two. Without the rules on five places, mirrors and size there were eight, among which two pairs that share nothing, late in the afternoon, each as in a mirror. One such floor joins two maps that do not belong together, and spoils both. With the mirrors ruled out but no limit on the size, the best map of two cameras that share nothing still put up to 12 of the 30 clearest pairs together; with it, 8.
- What those rules cost: at the two robots the floor is found 10 minutes later, and with the model that never saw the cows of the public barn one of its six floors stays a pair short of the ten. Of the links there 121 are right and 4 wrong, and 172 and 2 with the model that was trained on them.
- With the clock of one camera shifted by 31 to 121 minutes no floor was found in 91 runs, with two models. Between the eight cameras 3 of 168 did, all of two that do share a floor, and within half a cow of the right one: who lies still is there an hour later too. Ten pairs of tracks at one place each can fit a map by chance, so the pairs must have 20 places between them. Comparing with tracks paired at random let 4 of 49 false floors through, and finding the floor again without a part of the pairs 7 to 14: cows lie in rows, and so do those of another hour.
- One track is followed through 10 seconds out of sight. Taken as another after 5, it was many short tracks at one place each, and 15 of 49 shifted runs found a floor.

**The map.** What maps one picture to another does not say how a floor looks from above, and it holds for the middles of individuals, not for the floor under them. So once cameras share a floor, `views.py` works out how each hangs above it: how strongly it zooms, how much its lens bends lines, how far it looks down and hangs askew, how high and where it is and which way it looks. Nobody measures anything: individuals are about as large (`cameras.size`), so how large they are in the picture says how far away they are; the places where two cameras show the same one say how those hang to each other; and most of what is straight in a barn, such as a slat, a rail or a post, runs along one of its walls or upright, which says how a camera looks. What repeats evenly on the floor, such as its slats, is as far apart everywhere, so it is a ruler of unknown length for every part of the map. The numbers of all cameras that fit this best are found together (Levenberg-Marquardt), first from the individuals alone, starting from what cameras are usually like, and then from the 300 longest straight things in each empty picture too, at the turn of the barn that suits those best, and then three times with the ruler, which is read better from a better map. A map is only right when it puts half of the places that each two cameras share together, no further apart than `cameras.near_max`. It then stays as it is, so nothing jumps, until it is not right any more or there are twice as many places to make it from. A new one is kept the same way up. When a camera was moved, its floor is looked at anew first.

The picture under it is what the cameras see while nobody is there: every ten seconds each camera's picture in colour, without the individuals, brings what is kept a step nearer to itself on the register's background worker (off the detection thread), so what stood there for a while does not stay. A spot counts from five minutes on in which nobody was found there: a cow that lies still for hours is missed for a moment now and then, and a third to half of the time in the public barn. The floor is taken 0.4 of an individual's size below the middles. Every spot of the floor comes from the camera that shows it best, rendered in horizontal strips, a dark barn is made lighter, and what is light and dark on its floor is made to stand out. The map and its picture are kept in `maps.json` and `map-<name>.webp` each time floors were looked for; the app puts the boxes it draws anyway on it, by the same sums.

- In the public barn the middles of the cows are 0.6 m from where they were by its 3D labels (half of them; 1.2 m for nine in ten), which is as near as its measured cameras put the same boxes. The cameras look the way they do by its calibration to within about 2 degrees, and hang 0.8 to 1.4 m from where they were measured, in a barn of 24 by 12 m.
- Of three cameras straight above a public barn, the two next to each other found their floor after 50 minutes. The map is 11% too long and the part of one camera 20% too wide, by the floor plan. It was 15 and 42% when what is straight counted by how far its ends are off the plane through the camera: right below a camera everything is close to such a plane, so the fit could zoom as it liked. The same cow is 0.5 m apart on the two cameras. The cow model of the preset finds only one in five cows from straight above, so another model found them here.
- From the individuals alone the two cameras at the robots were 5 to 10 degrees off, so that the walkway they share bent where one picture goes over into the other. With what is straight it runs on, to within about a degree over 15 metres. The same named cow is 0.8 m apart on the two cameras, and 1.6 m for one in ten.
- Without the ruler, the slats of two cameras were drawn 9 to 13% apart in size, in three barns; with it 0 to 2%, also on parts of the floor that were kept out of the sums. The public barn has no slats, and its map stays as it was. How large the whole map is still rests on `cameras.size`, and nothing in the app depends on it.
- The floor of the public barn is 0.2 m from where its calibration has it (half of what the cameras show within 13 m; 0.4 m for nine tenths). It lies 0.45 of a size below the middles there. At the robots the joints between the slabs meet from 0.28. Choosing it per barn by where the cameras' pictures of it are most alike was worse: slats and slabs repeat, so at the robots it came out at 0.5 or 0.83 with one light or another, the last one whole slab off.
- Of the places that two cameras share right maps put 61 to 86% together, and ones made from shuffled, mirrored or turned places at most 36%.
- What stands up, such as a fence, lies flat on the map, away from the camera that shows it.

Tracks with different names are never joined, nor are two that were seen beside each other: in one picture for 10 seconds in all. A tracker often gives one individual two numbers for a moment, so less than that says little. Two that were joined and are then seen beside each other are parted, and the one that joined goes by its own names again.

### Names given

Whoever names an individual says a `Word`: a person in the app, a place it came out of, or a reader that read its tag. A person's word stands above the others; of the others the last one stands. A word on one track holds for the individual's other tracks, and one that contradicts what they go by parts the track from them. A word can be withdrawn, by the place that sees it was wrong or by a newer one, and then everything that was kept under it goes too.

**Places.** The server follows the systems that know who is at a place, such as a farm's milking robots, and passes on what happens there and whom they know; the detector knows no such system, and one run by itself gets no names from places. The exit is one point in the picture, and the track first seen there whose outline comes over it is the individual the place says it let out. A point, not an area: on eight recorded hours at two robots, an area of a cow's size at the best spot named 64 of 83 and 61 of 75 cows right and 8 and none wrong, and a point 69 and 68 with 1 and none wrong, over a wider range of spots. A track that was first seen elsewhere is a passer-by, whatever it walks through, unless it stood still for most of the visit and walked from there straight over the exit: a model that follows individuals inside the place never sees them for the first time at its exit. In four hours at a robot that named 69 of 83 cows right instead of 49 with a small model that does, and as many as before with a large one that does not, with one wrong either way. The place may speak seconds after the camera saw the individual leave, and an individual the place refuses twice within `departure.repeat_max` never left, so its name is withdrawn.

A place that lets one out the moment it identifies it, such as a selection gate, is one they walk through in a row. There a track gets the name that the gate gave before the camera first saw it, however long the individual waited in between, and never one from after that, which is of the one behind. When two names are left the camera missed somebody, and that track gets none, so that the names after it do not shift. On a recording of 41 cows at one gate this named 36 right and none wrong; letting the gate speak later, as at a robot, named 24 right and 9 wrong.

With `"auto"` the exit is found: the spot where tracks go in their first three seconds in at least half of the times the place let one out, and ten times as often then as otherwise, twice in a row. Not only where they begin: a model that sees individuals inside the place first sees each of them somewhere else, and with a small one that found no exit in 90 minutes at a robot. It is looked for from 20 let-outs on and in the last 30 only: at one robot by night the cows let out were first seen further on, which after 11 let-outs passed for the exit, and a night in which nobody was seen coming out once hid the exit for four hours of the next day. With the let-outs moved to other moments, 48 of 3,000 runs of four hours found a point, so a camera that cannot see the exit should not be told to find it.

**Readers.** The finder looks at a whole picture for words, and each word hangs on the individual whose outline its middle is nearest to, unless another is almost as near. Close to a camera a model often outlines a cow's head and her body apart, with the tag between them. All tags are about as large, so a word's height tells how long a cow is there, and outlines that are together no longer than that (`length_max`) are of one cow and both get her name. A name counts when it matches the pattern, someone in the herd carries it and it was read alike on `reads_min` pictures, somewhere else on each: what a camera writes in its picture, such as the year, or hangs on a wall never moves. For the same reason a word is not read again while it stays where it was. A camera that a reader reads keeps its pictures at full width for it, since a tag is a few pixels high in the shrunk ones: of 18 cows whose tag could be read on four recorded hours, a picture 1280 wide named 13 to 16, one of them wrong.

### Pictures kept

A track seen for 4 seconds, or gone sooner, is saved as a sighting with its four best pictures, which a person can name. An individual that comes by a name is followed for up to `visit.time_max` seconds, and a picture is kept under the name when the likeness model finds it under `alike_max` like every picture kept there. Another side, another light or another place teaches a model most, so nothing asks which side a picture shows, and a name whose looks are all kept keeps no more. The likeness model is a plain one: a model trained to recognise finds one individual's pictures alike, and so says little about how they differ.

A picture is judged by what of it others fill: no more than `visit.covered_max` of the box may lie inside others' outlines. By the boxes alone, a cow whose neighbour waited beside her for her whole visit kept no picture. And a tracker's number can move to a neighbour: a picture that looks more like another individual seen beside the track than like the track itself counts for nobody. After three of those in a row the number is taken to be on that neighbour, unless the neighbour is in the picture itself and looks like itself: two cows that lie side by side fill each other's boxes. Then the two change numbers: the number goes on as the neighbour, under its name, and the tracker often finds the first one again under the neighbour's. Who was seen beside the number since it moved was not beside the first, and where it was since is where the neighbour was, so an event from before or after the move finds the right one.

### Recognising

- **What the model sees.** The box with everything outside the outline grey, as its training pictures were, or with the model's own `letterbox`. Infrared pictures are brightened first, by one factor for the whole individual, so a black coat stays black. They are compared in grey, with a gallery of all named sightings in grey, and get a threshold of their own.
- **Adapted.** Pictures from one place share its floor, light and angle, which makes everyone there seem alike. The mean named sighting is taken off every picture, and the directions in which one individual varies from one occasion to the next are damped. This is learnt from the installation's own names, without training. On two public herds it brought wrong names from 100 to 46 and names from 25 to 33 % of the tracks.
- **Scored.** An individual's similarity is the mean of its two most similar named pictures, averaged over all pictures of the track and of those joined with it, less what the individual resembles everyone. The score takes a share of the runner-up's similarity off, so a track that resembles two individuals is named less readily.
- **The threshold** is the installation's own: a threshold copied from another herd is not safe. The named sightings of each occasion are asked against those of the others, as if they were new, with 40 % of the individuals withheld as strangers, and the threshold is the lowest score from which `precision` of the names are right. With 25 % withheld, unknown individuals got a name twice as often (6.3 and 5.4 % of their tracks against 3.2 and 2.7). A sighting that a person named with a Yes to the detector's own guess never asks: those are the easy ones, and with them 13 of 222 unknown tracks were named instead of 7. There is no threshold, and nobody is recognised, until two individuals are named on two occasions.
- **Decided together.** Those that are in one picture now, or were seen beside each other, are different individuals, so a name one of them has is out of the running for the others. That only ever takes a name away, so standing beside a known individual makes nobody likelier. The surest goes first. A name recognised before stays down to 0.04 below the threshold while it is still the likeliest, so it does not flicker.
- **Doubted.** A robot can hold another individual than it says. A sighting whose name came from a provider and that clearly looks like someone else is left out of the gallery, and one that would be recognised as someone else is listed in `seen.json` for a person to look at. A person's own word is never doubted.

A herd grows and names keep coming, so nothing waits for a new gallery: it is made on its own thread while the last one serves. The threshold of a large gallery takes minutes. It is set again once nobody has changed a name for half a minute after a person did, when the named sightings grew or shrank by a tenth, and after an update of the application, and the last one stands meanwhile. `thresholds.json` keeps it with what it was set from, so a start alone does not set it again.

### Events

Delivery asks the `EventIdentifier` port who was in an event, after verification and before the destinations, and waits for the latest names. They are the individuals that the event's boxes are about on at least half of its pictures, whatever detector found it: one that finds a mounting as one box needs to follow nobody itself. A box is about those with half of their own box or more inside it, and, when it is at most a third as large, about the only one with half of it or more in theirs (`whose`). On six pictures of calvings all ten signs, from a tail to a calf, lay for 77% or more in the cow's box and were at most 17% as large; on eight of mountings no box was small enough to be on a cow beside it. Names are extra. When they cannot be given, for whatever reason, the event is delivered without them and with the reason in `individuals_error`.

### Files

Each kind has a folder of its own under `individuals/`, such as `individuals/cow/`. [`contract/individuals.py`](src/aidetector/contract/individuals.py) lists its files and who writes each: a person's changes are all in `names.json`, which only the server writes, and the rest is the detector's. Files are written whole, beside the old one, and then put in its place. One that is not understood is made again, except `names.json`, which holds a person's work: it is left as it is, and the reason is logged and given with each event until it can be read.

A model key, the start of the model file's SHA-256, is part of the name of every file with embeddings. After a change of model the named sightings are embedded again from their pictures, so names survive it. The models are any ONNX files that keep to the contract in [`embedding.py`](src/aidetector/adapters/embedding.py).

## Configuration boundary

`config.json` holds everything a person sets, also what only the server uses, such as names and presets. Cameras, recipients and AI connections are told once and used by their ID; one that is used and not there is an error. Exporters, questions and model names accept a single value or a list, and the boundary normalizes them once. Reading or checking configuration never rewrites the file. Defaults are deterministic and do not depend on hardware.

Configuration owns source syntax and the finite-or-live distinction through a pure classifier; file existence and camera availability are runtime concerns. URLs for sources, webhooks and health use strict Pydantic validation and keep the validated string as written, including credentials. Disk categories are single directory names, enforced by the same constraint in Python and in the generated schema, which preserves the `detections/<category>/<stage>/<timestamp>/` layout the server's reader depends on. Secrets are excluded from reprs and logs.

## Resource ownership

- **Runtime** owns the workers and their stop signal. Each detector has a processing thread (inference and event assembly) and a delivery thread (cooldown, verification, exports) joined by a bounded queue, which applies backpressure instead of retaining image sequences. Bootstrap supplies JPEG (quality 85) window compression to keep open and queued events compact. Two threads that all detectors share do it beside detection, which waits while eight pictures are not done. A picture that cannot be compressed fails the delivery that needs it. Workers release a completed event before blocking for more work.
- **Bootstrap** owns one `StreamPool` per run. Every live subscription is registered before any capture opens; there is one capture thread per camera, and they open beside each other, so a camera that does not answer keeps no other waiting. The pool closes before model teardown, also when startup fails part-way.
- **A `StreamSource`** is one detector's subscription, with its own sampling interval, width and bounded unread buffer. Subscribers that want the same width share one resized frame, and a camera's picture is resized outside the subscription's lock, so a detector's other cameras do not wait for it. A picture is shrunk by halving while it is at least twice as wide, which averages each four pixels, and by bilinear interpolation for what is left: averaging at any other ratio takes many times as long, and a camera whose pictures are handled slower than they arrive falls behind until its connection drops. Every frame is decoded, because later frames depend on it, but a frame is converted to a BGR picture only when a subscription will keep it: at camera resolutions that conversion costs more than decoding, so a camera whose detectors sample at an interval no longer converts the frames in between. With an interval, a detector's cameras are sampled at the same moments, the multiples of the interval, rather than an interval after each camera's own last sample, and a batch waits briefly (at most 0.1 s, and at most half the interval) for the cameras due at the moment the first sample was taken at, so they reach inference together; a camera that missed the moment before as well is not waited for, so one that is offline does not hold the others up. A slow detector drops its own oldest frames; it cannot block acquisition or consume another detector's frames. File readers stay independent because they advance with each detector's media time.
- **Inference**: bootstrap enters `inference_runtime` once per run, `open_detector` once per YOLO model and `open_finder` once per reader; both open their model with `open_model`. Each context releases what it opened, including after a failure during startup. A detector's YOLO adapter owns its tracking state, keeping one persistent tracker instance per source and running inference only on the active sources present in each batch rather than padding absent cameras with repeated frames. It opens the tracker, Ultralytics Tracker, with settings of its own (`tracker.yaml`), because individuals are recognised per track. That tracker tells neighbours apart by the detection model's own finest feature map, which a converted model returns only when it was converted to (`embed` in `conversion.py`, for a model that tracks). It reckons in seconds, so each batch tells it the rate of each active source, from the times of that source's frames; a first frame or repeated timestamp counts as no time. It shows an object from the second or third frame it is seen in, so a single picture shows none. It names the SDK's suppression threshold, its number of boxes a picture and outlines at the model's size as well (`SDK_SETTINGS`, `MAX_DETECTIONS`), so that an Ultralytics upgrade changes no detection: with them, 8.4.239 gave the boxes, track numbers and confidences of 8.4.177 on a recorded clip. The tracker and these settings are named where the backend is built, since the SDK builds a second one when a prediction names other settings.
- **Health**: the adapter performs timed requests behind the `HealthMonitor` port and starts no thread of its own. Runtime runs it beside the workers and stops it when the last finite detector ends.

Shutdown attempts every registered stop before joining, so one failed stop cannot block the others, and each worker logs its own unexpected failure before it propagates. Expected live-source failures reconnect with an interruptible delay; invalid configuration and programming errors do not loop.

## Inference backends

What runs the models is chosen in the inference adapters; the domain and application never see it. `inference_runtime` loads the libraries once per run and says how checkpoints are run: by PyTorch on an NVIDIA card, by Core ML on a Mac without a configured ONNX provider, by ONNX Runtime everywhere else. The model of the [individuals](#individuals) is an ONNX model like any other here, so it alone also makes ONNX Runtime choose its providers when every YOLO model is a checkpoint.

- **Prepared models** (`prepared_models.py`): what is made of a model for this computer is kept in `models/prepared/<key>/`, named after the contents of the model and everything it is made with, and is there complete or not at all. The original is never changed. A model that monitoring cannot do without is made before it starts, and a failure is an error. One that only makes it faster is made in the background, one after the other, while monitoring runs without it; when that is done one `models_ready` record asks the server to start it anew once. Nothing is swapped in a running process. If making or opening it fails, is cut off or takes more than half an hour, `<key>.failed` holds the version and the reason, and the first start of monitoring a day later, or of another version, tries again. Pause and quit end the work without that delay.
- **Helpers** (`helper.py`): native code that looks for hardware or prepares a model may crash, hang or clash with other libraries. `run_helper` has a process of its own run one function, with a time limit; what it prints comes in the detector's log, and it ends when the detector does. This is how Windows ML is asked for its providers, DirectML is tried out, and engines and compiled models are made and tested.
- **ONNX and Core ML** (`conversion.py`): the SDK converts a checkpoint inside `run_helper` so PyTorch, `coremltools`, and ONNX exporter allocations are reclaimed completely when conversion ends. An ONNX model is checked before it is kept.
- **Half precision** (`half_precision.py`): the model that recognises individuals runs in FP16 wherever the models that detect do, except on Core ML, which takes half the memory. It is converted once, in a helper, since what a conversion takes of a process stays with it. What it sees stays named after the original, so nothing kept of an individual is made again.
- **macOS**: the SDK runs Core ML models on the processor and the Neural Engine. Each is FP16 and takes pictures of one shape, one at a time. Startup caches a checkpoint's class names once in a helper without compiling an unused square package; the first picture of each camera shape converts (in a helper) and opens only the package for that shape. An ONNX model that ONNX Runtime runs on Core ML is compiled at its first start, which the log says, and kept in `models/prepared/core-ml/`, so a large one is not compiled again at every start. Only the copy for a model file's current contents and ONNX Runtime version is kept: it is gigabytes for a large model.
- **NVIDIA**: on Windows the server prepares a Python environment with CUDA and starts the same CLI in it (see [distribution](../distribution/README.md#windows-nvidia-runtime)), on compute capability 8.0 and later with `--prefer-tensorrt`; the ARM64 image for Jetsons starts it that way too. A process without a CUDA device, such as a container started without the card, detects on the processor through ONNX Runtime. Without TensorRT engines, ONNX models run on CUDA with heuristic cuDNN algorithm search and without an unbounded cuDNN workspace or CPU memory arena: ONNX Runtime has TensorRT too, but builds the engine again at every start, 80 seconds for the Cow preset's model on an RTX 5060 Ti, so that is only used when asked for.
- **TensorRT engines** (`tensorrt.py`): PyTorch runs checkpoints and ONNX Runtime runs ONNX embedding models until cached TensorRT engines exist, which are made in the background. A card that shares the computer's memory, as on a Jetson, has too little left beside open models, so there every checkpoint and ONNX embedding engine is made before the first model opens; when every accelerated ONNX model has a TensorRT engine, ONNX Runtime's CUDA provider is not loaded at all. Every TensorRT engine in the process shares one CUDA activation scratch pool (`TensorRTWorkspace`), disables auxiliary stream scratch buffers (`max_aux_streams = 0`), tunes its optimal input height for widescreen cameras while bounding the maximum to `imgsz`, and caps the engine batch size to 4 on integrated GPUs with transparent chunking for larger camera counts. None replays a CUDA graph: one is only valid while its context stays as it was, and the number of pictures changes from batch to batch. ONNX embedding engines carry their metadata header inside the `.engine` file and normalise uploaded `uint8` crops on the GPU. The key includes the card, the driver and the versions of the libraries. The builder's 2 GiB workspace is scratch space, not a limit on GPU memory: weights and the running detectors come on top, and a build slows inference while it runs. Only automatic engines may fall back to PyTorch or ONNX Runtime; one that the user supplied may not.
- **Windows ML** (`windows_ml.py`): a helper finds and prepares the providers, because PyWinRT [conflicts](https://ryzenai.docs.amd.com/en/latest/winml/troubleshooting.html) with TensorRT RTX in one process. Automatic selection prefers vendor GPUs, then built-in DirectML, then CPU devices; experimental WebGPU is only used when asked for. A downloaded provider that is not available is skipped, and CPU fallback carries a notice, but a provider that was asked for stays a visible failure. Before automatic selection includes DirectML, a helper runs a tiny matrix multiplication on it: a crash, a wrong result or thirty seconds without one leaves it out. DirectML shares a session only with CPU, and without parallel execution, as its runtime requires.
- **Windows ML compiled models** (`compiled_models.py`): a vendor provider such as AMD's may compile a model at its first inference, for minutes, and again in every new process; monitoring would count that as a stalled detector and restart it. So when automatic selection picks a downloaded provider and DirectML can run the same model, monitoring starts on DirectML and a helper compiles the model in the background. It then opens the result and requires every batch size up to the source count, on square, 4:3 and 16:9 pictures, to finish its first run within sixty seconds. A provider that compiles nothing is tested with the model as it is. An explicitly configured provider runs directly.

## The server

`aidetector --serve` is another process of the same program. What people set and see goes through it, and it starts the detector, with `--managed`, and watches it. It imports no inference library (a contract in [`.importlinter`](.importlinter)), so it starts in a second, answers while a model is prepared, and goes on when inference crashes. A full disk does not keep it from starting, nor monitoring: only what a person changes has to be saved. On a computer the [app](../app/ARCHITECTURE.md#on-the-computer-that-watches) starts the server, and in Docker the container does.

| Part | Owns |
| --- | --- |
| [`main.py`](src/aidetector/server/main.py) | Where it listens: port 80, else the first free one of 8070 to 8079, and there again the next time. `server.json` says where while it runs. With `--attached` it stops when the program that started it says so, or is gone. |
| [`installation.py`](src/aidetector/server/installation.py) | `Installation`: every part below, put together, and what goes on by itself, such as taking newer presets. |
| [`api/`](src/aidetector/server/api/) | What the app asks, under `/api/v1`, a module for each part of the app, and the app for browsers at `/`. `Snapshot` holds all that a person set, and every change answers with it. What goes wrong is a [`Problem`](src/aidetector/server/problems.py), a code that the app puts into words. |
| [`settings/`](src/aidetector/server/settings/) | `config.json`: `store.py` reads and saves it, one change at a time; a change is a function from settings to settings, in the module of what it is about; `presets.py` and `following.py` are what they follow, and `layers.py` how that goes together with what a person changed of it; `kinds.py` tells what a system knows of an individual, in the texts of its kind; `version_1_0.py` is all that knows the old form. |
| [`monitoring/`](src/aidetector/server/monitoring/) | The detector's process, of which `supervisor.py` alone is the owner; how far it is, by its status records; when each camera was watched, the notices when one is not, and CUDA on Windows, with TensorRT, which is installed while monitoring runs without it. |
| [`cameras/`](src/aidetector/server/cameras/), [`live.py`](src/aidetector/server/live.py) | Finding cameras, checking one before it is saved, following one whose address changed; what they show to whoever looks. |
| [`telegram/`](src/aidetector/server/telegram/), [`ntfy.py`](src/aidetector/server/ntfy.py), [`texts.py`](src/aidetector/server/texts.py) | Connecting a chat and the reviews under alerts, the phone alarm, and the few words the server sends itself. |
| [`phones.py`](src/aidetector/server/phones.py), [`push.py`](src/aidetector/server/push.py) | [Alerts on the phones](#alerts-on-phones) that have the app. |
| [`providers/`](src/aidetector/server/providers/) | The systems that know individuals, such as Agrigate: each a module with a `Provider`. One passes on its own fields; the [file of the kind](../config/README.md#kinds) has the texts they go in. While the detector runs, the server looks every minute whether each still answers, and so do the systems it asks itself (`upstreams`); after five minutes without, the status says what is `out_of_reach`. |
| [`recordings.py`](src/aidetector/server/recordings.py), [`individuals.py`](src/aidetector/server/individuals.py), [`models.py`](src/aidetector/server/models.py), [`storage.py`](src/aidetector/server/storage.py) | What the detector wrote, as people look through it, name it and remove it. Of a recording, no more is read than its folder tells until it is shown, or a filter asks for what is in it. |
| [`matters.py`](src/aidetector/server/matters.py) | [What asks for a person](#what-asks-for-a-person), made of the recordings each time that somebody looks. |
| [`downloads/`](src/aidetector/server/downloads/), [`logs.py`](src/aidetector/server/logs.py) | Backups, recordings and diagnostics as a ZIP that is sent while it is made; the log, without secrets. |
| [`access.py`](src/aidetector/server/access.py), [`notes.py`](src/aidetector/server/notes.py), [`awake.py`](src/aidetector/server/awake.py) | Which devices may use it: the app on this computer, and others once they gave a code. `app.json`. The computer not falling asleep while cameras are watched. |

### What asks for a person

The detector records one event at a time. To the people of a farm, all the times that a cow is mounted in a day are one matter: she is in heat. [`matters.py`](src/aidetector/server/matters.py) puts the events together as they are about somebody, and nothing of it is kept: a name that is given later, or a recording that is removed, changes it at once.

- Events for the same detector preset that follow each other within 24 hours belong together when the same individual is in them. In a mounting there are two, and one recording does not tell which of them it is about, so a matter is about the one who is in more of them than anybody else. As long as there is no such one, it is about each of them.
- Where nobody is recognised, those on one camera within an hour belong together.
- What it is called, whether it can wait and when something is best done about it come from the [kind](../config/README.md#kinds). An event without that is called as its detector, and one of nothing but a hint, such as a raised tail, as that hint; it can wait, and is another matter than the calving that may follow, since a person judges each.
- When nobody in it is known, it tells whom it can be about: those for whom the connected system says that this is to come, such as the cows that are expected to calve, the nearest day first. An alert says so too, on Telegram by way of `words`.
- 24 hours after its last event it no longer asks for anybody.
- Once a person reviewed one of its recordings, here or on Telegram, or said that they saw it, it asks for nobody either. What is [so for a while](../config/README.md#kinds), such as being in heat, goes on: what is seen of the same individual after that still belongs to it. Of an unknown one, or of anything else, that is a new matter.

What a person does about it is written into `metadata.json` of each of its recordings, as `handling`: when phones ring again, or that somebody saw it. Right and wrong are the review of the recordings, as from the buttons on Telegram, so whatever learns from reviews learns from this. For `later`, the server has the phone alarm ring again.

`GET /attention` also has what is [to come](../config/README.md#what-there-is-to-tell-of-one) by what that system knows: it is worked out each time, for the day that it is. Nothing is kept about individuals that belongs in a farm's own system, such as an insemination.

### Alerts on phones

A phone with the app is alerted wherever it is, by [Web Push](https://www.rfc-editor.org/rfc/rfc8030). When it asks for alerts it says where its messages go, usually to Google's push service, and with which key they are encrypted for it alone. The server signs each with a key of its own, made at the first use and kept in `app.json`, for which nobody has to register.

A message holds 4 kB, so all of it is small. The detector gives an event as `alert`, with the cut-out of its best picture, and then as `alert_clip` the eight seconds around that, 426 pixels wide. `Phones` puts the event into the words of each phone's language and sends it with the picture as AVIF, in one message that wakes the phone. The clip follows in parts that do not, about eight. What cannot be sent is tried again until it is of no use any more: an alert after a day, a part of a clip after half an hour. No more than 60 parts wait for a phone at a time, because Google drops everything that waits, alerts too, above a hundred.

A phone that the service says is gone, or that is disconnected in the app, gets nothing any more.

Its tests, in [`tests/server/`](tests/server/), are of what the app asks and gets. Programs that stand in for the detector, FFmpeg and uv are in `programs/`, and requests to the outside are answered by the tests. [`tests/e2e/`](tests/e2e/) goes from setup to an alert on Telegram with the real detector.

## The connection with the server

The [server](#the-server) starts the detector with `--managed`. From then on the two tell each other what they need to know over the process's output and input, a line of JSON each, as [`contract/messages.py`](src/aidetector/contract/messages.py) defines them. None of it reaches the domain. A run without `--managed` reads no input and shows nothing live.

| Message | Says |
| --- | --- |
| `status` | How far a detector is and what goes well or wrong, with the IDs of the camera, the detector and the destination (`disk-N`, `telegram-N`, `webhook-N`, `alarm` or `app`), and a `reason` from a fixed list where there is more to say: the app puts it into words. The server derives readiness from these and their freshness, never from log text or from the process having started. |
| `cameras`, `picture`, `frame` | What there is to see [live](#live-pictures). |
| `alert`, `alert_clip` | An event for the [phones that have the app](#alerts-on-phones), and its clip once that is made. |
| `watch` | To the detector: what someone looks at now. |
| `happened`, `known` | To the detector: what an outside system says happened at its [places](#names-given), and which individuals it knows, with what messages can tell of each. |
| `words` | To the detector: how its messages on Telegram say something in the language of the app, such as `Cow {name}` for an individual of a kind, and whom an alert can be about when nobody in it is known. A detector run alone has English of its own. |
| `stop` | To the detector: finish what was seen, deliver it and stop. The end of the input means the same, so a detector never outlives its server. |

Whoever has something to tell leaves it at the [`Pipe`](src/aidetector/adapters/pipe.py), whose own thread writes it, so a server that reads slowly holds up neither a camera nor an event. Status records arrive in order, the frequent ones at most once a second per camera and detector. Of pictures and boxes only the newest waits, and it is made when its turn comes. Whatever else is printed, also by a library, goes to the error output with the log.

Managed monitoring is continuous: the server restarts the detector after any unexpected exit. A run by itself finishes at the end of its files and reports its exit status.

The delivery use case gives each `EventResult` an ID shared by all destinations: a recording and a webhook carry it as `event_id`, and Telegram has it in the review buttons. Receiving reviews and writing them into `metadata.json` belongs to the server.

Logs are for people and are a separate concern: the diagnostics adapter writes the console and a rotating `logs/detector.log`, redacts credentials in messages and tracebacks, and names cameras by their ID, never by address.

### Live pictures

[`LiveView`](src/aidetector/adapters/live_view.py) sends what someone looks at and nothing else: of each watched camera a picture of 960 pixels wide and, per detector, the boxes of the newest picture it looked at, both at most eight times a second. The pictures are those of the connection that detection has already, since some cameras allow no second one and each decodes the whole stream again; `cameras` says which the detector reads. The server connects to any other camera itself.

`DetectionPipeline` calls its `PublishObservation` callback after inference and before event assembly, with the observation and, where its source kept that for a reader, the frame's picture as the camera gave it. With [individuals](#individuals), the same observations go to those who follow them. Publishing creates no event, changes no score and does not depend on what is recorded or alerted. A frame says how long it holds when nothing newer comes (`valid_for`), and its boxes are in pixels of the picture it gives the size of, so they can be laid over any other size of the same view.
