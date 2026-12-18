/** Generated from config/config.schema.json. Run pnpm schema:generate; do not edit. */

export type $Schema = string | null;
/**
 * @minItems 1
 */
export type Detectors = [DetectorConfig, ...DetectorConfig[]];
export type Source = string | [string, ...string[]];
export type Interval = number;
export type FrameRetention = number;
export type FramesWidth = number;
export type Model = string;
export type Task = 'detect' | 'segment';
export type Confidence =
	| number
	| {
			/**
			 * This interface was referenced by `undefined`'s JSON-Schema definition
			 * via the `patternProperty` "\S".
			 */
			[k: string]: number;
	  };
export type Tracking = boolean;
export type FastTracker = boolean;
export type TimeMax =
	| number
	| {
			/**
			 * This interface was referenced by `undefined`'s JSON-Schema definition
			 * via the `patternProperty` "\S".
			 */
			[k: string]: number;
	  };
export type Timeout =
	| number
	| {
			/**
			 * This interface was referenced by `undefined`'s JSON-Schema definition
			 * via the `patternProperty` "\S".
			 */
			[k: string]: number;
	  };
export type Cooldown =
	| number
	| {
			/**
			 * This interface was referenced by `undefined`'s JSON-Schema definition
			 * via the `patternProperty` "\S".
			 */
			[k: string]: number;
	  };
export type IncludeTrailingTime = number;
export type FramesMin =
	| number
	| {
			/**
			 * This interface was referenced by `undefined`'s JSON-Schema definition
			 * via the `patternProperty` "\S".
			 */
			[k: string]: number;
	  };
export type Imgsz = number;
export type Classifier = ClassifierConfig | ClassifierConfig[] | null;
export type Model1 = string;
export type Confidence1 =
	| number
	| {
			/**
			 * This interface was referenced by `undefined`'s JSON-Schema definition
			 * via the `patternProperty` "\S".
			 */
			[k: string]: number;
	  };
export type Padding = number;
export type MinBoxPx = number;
export type Interval1 = number;
export type Sources = string | string[] | null;
export type Enabled = boolean;
export type NegThreshold = number;
export type PosThreshold = number;
export type Margin = number;
export type SameCameraBonus = number;
export type Yolo = YoloVerifierRule | YoloVerifierRule[] | null;
export type Model2 = string;
export type Classes = string | string[] | null;
export type ConfirmClasses = string | string[] | null;
export type Confidence2 =
	| number
	| {
			/**
			 * This interface was referenced by `undefined`'s JSON-Schema definition
			 * via the `patternProperty` "\S".
			 */
			[k: string]: number;
	  };
export type Imgsz1 = number;
export type MaxFrames = number;
export type MinHits = number;
export type HighConfidence = number;
export type OverlapPadding = number;
export type AllowAnywhere = string | string[] | null;
export type Vlm = VLMConfig | VLMConfig[] | null;
export type Prompt = string;
export type Model3 = string | string[];
export type Key = string | null;
export type Url = string | null;
export type Strategy = 'IMAGE' | 'VIDEO';
export type CropPadding = number;
export type Timeout1 = number;
export type Attempts = number;
export type Disk = DiskConfig | DiskConfig[] | null;
export type Confidence3 =
	| number
	| {
			/**
			 * This interface was referenced by `undefined`'s JSON-Schema definition
			 * via the `patternProperty` "\S".
			 */
			[k: string]: number;
	  }
	| null;
export type CropPadding1 = number;
export type ExportRejected = boolean;
/**
 * Single category directory name under detections/.
 */
export type Directory = string | null;
export type Strategy1 = 'ALL' | 'BEST';
export type Telegram = TelegramConfig | TelegramConfig[] | null;
export type Confidence4 =
	| number
	| {
			/**
			 * This interface was referenced by `undefined`'s JSON-Schema definition
			 * via the `patternProperty` "\S".
			 */
			[k: string]: number;
	  }
	| null;
export type CropPadding2 = number;
export type ExportRejected1 = boolean;
export type IncludeImage = boolean;
export type IncludePlot = boolean;
export type IncludeCrop = boolean;
export type IncludeVideo = boolean;
export type VideoWidth = number | null;
export type VideoCrf = number;
export type Token = string;
export type Chat = string;
export type AlertEvery = number;
export type Start = string;
export type End = string;
export type Timeout2 = number;
export type Webhook = WebhookConfig | WebhookConfig[] | null;
export type Url1 = string;
export type Method = 'GET' | 'POST' | 'PUT' | 'PATCH' | 'DELETE' | 'HEAD';
export type Timeout3 = number;
export type Headers1 = {
	[k: string]: string;
} | null;
export type Body = string | null;
export type Confidence5 =
	| number
	| {
			/**
			 * This interface was referenced by `undefined`'s JSON-Schema definition
			 * via the `patternProperty` "\S".
			 */
			[k: string]: number;
	  }
	| null;
export type CropPadding3 = number;
export type ExportRejected2 = boolean;
export type IncludeImage1 = boolean;
export type IncludePlot1 = boolean;
export type IncludeCrop1 = boolean;
export type IncludeVideo1 = boolean;
export type VideoWidth1 = number | null;
export type VideoCrf1 = number;
export type Token1 = string | null;
/**
 * binary: form fields and files; base64: JSON; none: no content; file: the first chosen picture or video as the whole body, or `body` without one.
 */
export type DataType = 'binary' | 'base64' | 'none' | 'file';
export type DataMax = number | null;
export type Provider = string | null;
export type Winml = boolean;
export type Opset = number;
export type Url2 = string;
export type Method1 = 'GET' | 'POST' | 'PUT' | 'PATCH' | 'DELETE' | 'HEAD';
export type Timeout4 = number;
export type Headers2 = {
	[k: string]: string;
} | null;
export type Body1 = string | null;
export type Interval2 = number;
/**
 * ONNX embedding model that recognises individuals, as a path or an http(s) URL ending in .onnx. Without one, an individual has the name a person or a provider gave it for as long as it is tracked.
 */
export type Model4 = string | null;
/**
 * Detection classes whose tracked objects are individuals.
 */
export type Labels = string | string[];
/**
 * Share of names that must be right when the installation sets its naming threshold from its own named sightings.
 */
export type Precision = number;
/**
 * Where the farm service answers.
 */
export type Url3 = string;
/**
 * The farm service's token, when it asks for one.
 */
export type Token2 = string | null;
/**
 * ONNX model that finds, in a picture of an individual, what carries its name, such as a tag, as a path or an http(s) URL ending in .onnx.
 */
export type Finder = string;
/**
 * ONNX model that finds the lines of text on what was found, as a path or an http(s) URL ending in .onnx. Without it, what was found is a yellow tag, as cows wear: it is straightened on its yellow and read the four ways up, on four strips of it, since the large digits sit lowest; in an infrared picture, without colour, the finds are the light patches a tag gives. Then, with `herd`, a read the reader is not sure of is the animal whose number fits its characters best, when that is at least ten in a hundred and thirty times likelier than the next.
 */
export type Lines = string | null;
/**
 * ONNX model that reads a line of text, as a path or an http(s) URL ending in .onnx.
 */
export type Reader = string;
/**
 * The characters the reader may read, such as 0123456789, of those its model knows; all of them unless given.
 */
export type Characters = string | null;
/**
 * Regular expression that the whole of a read has to match to count; its first group, when it has one, is the name, so (\d{4})\d? takes four digits and leaves out a check digit after them. Every read counts unless given.
 */
export type Pattern = string | null;
/**
 * Seconds between two looks at a track's picture.
 */
export type Interval3 = number;
/**
 * Pixels high what the finder found has to be; smaller characters read as noise.
 */
export type HeightMin = number;
/**
 * How sure the finder must be of what it found.
 */
export type FinderConfidence = number;
/**
 * How sure the lines model must be of a line of text.
 */
export type LinesConfidence = number;
/**
 * Share of its size kept around an individual's box and around what the finder found, so what sticks out of a box, such as an ear, and what hangs tilted are whole.
 */
export type Margin1 = number;
/**
 * Share of its size kept around a line of text.
 */
export type LineMargin = number;
/**
 * How sure the reader must be of the character of a name it is least sure of, for the read to count.
 */
export type Confidence6 = number;
/**
 * Pictures a name must be read on so, to be the individual's name. Reading yellow tags with `herd`, two are enough when the reader was sure of one of them by itself, and one when the digits it is sure of fit only one animal.
 */
export type ReadsMin = number;
/**
 * The tallest finds of a track that are kept as pictures, to train a reader with.
 */
export type KeptMax = number;
/**
 * Count only a read that is the number of one animal of the herd Agrigate's farm service knows, and name her by her number there, the number its places name her by, so that a reader and a place never give one individual two names. A read is an animal's when it is her work number, or the end of her life number without its last character, the check digit, such as the four digits on a Dutch ear tag. A read that is no animal's, or more than one's, does not count. Requires `agrigate`.
 */
export type Herd = boolean;
/**
 * Look for what carries a name in the whole picture, every `interval` seconds per camera, rather than in each individual's, and give a find to the one individual it hangs on; a find on two, or within another's box, is nobody's. The finder then sees the whole camera picture, so the detector keeps it at the camera's own width (`frames_width`) for the reader to see the characters sharp.
 */
export type WholePicture = boolean;
/**
 * The camera sources this reader reads on, of those whose detector follows the individuals; all of them unless given. An empty list reads on none, so the reader is off.
 */
export type Cameras = string[] | null;
/**
 * Seconds a track must still be followed after its outline came over the exit before it counts as having come out.
 */
export type InsideMin = number;
/**
 * Seconds before it came over the exit from which the provider's word counts.
 */
export type NamedMax = number;
/**
 * Seconds after it was first seen within which one whose box stays over the exit until its outline reaches it counts as first seen there; an individual that steps out is often first seen just beside it or momentarily split by gate bars.
 */
export type AppearedMax = number;
/**
 * Seconds one that came out waits for the place to say that it let it out; the camera may see it leave before the place says so.
 */
export type EarlyMax = number;
/**
 * Seconds within which another refusal of the same individual cancels the previous refused track's naming and pictures, since it never left the place.
 */
export type RepeatMax = number;
/**
 * The picture is laid out in this many columns of cells; an individual first seen counts in its cell and the eight around it.
 */
export type Columns = number;
/**
 * And in this many rows.
 */
export type Rows = number;
/**
 * Seconds before the place lets an individual out from which one first seen may be it; the camera may see it leave before the place says so.
 */
export type Before = number;
/**
 * Seconds after the place identifies the next until which one first seen may be the one it let out.
 */
export type After = number;
/**
 * Seconds after it let one out until which that one may be first seen, where the place identifies no next one sooner.
 */
export type WaitedMax = number;
/**
 * Seconds a track must be followed to count as an individual first seen.
 */
export type LivedMin = number;
/**
 * How many individuals the place must have let out before its exit is looked for.
 */
export type LetOutMin = number;
/**
 * An exit's cell had an individual first seen in at least this share of the times the place let one out.
 */
export type ShareMin = number;
/**
 * And individuals are first seen there at least this many times as often in those times as in the rest of the time.
 */
export type ContrastMin = number;
/**
 * The exit is also looked for among the last individuals the place let out alone, from this many on: a camera that saw none of them come out for a night finds it the next day all the same.
 */
export type RecentMin = number;
/**
 * And among at most this many of them.
 */
export type RecentMax = number;
/**
 * How many times in a row, each after the place let another one out, the exit must be found before it counts.
 */
export type FoundMin = number;
/**
 * And it lies at most this far from where it was found the time before, as a fraction of the picture's width and height.
 */
export type MovedMax = number;
/**
 * ONNX embedding model that says how alike two pictures are, as a path or an http(s) URL ending in .onnx. It runs on the processor and need not know the individuals; the numbers below belong to it.
 */
export type Model5 = string;
/**
 * Side, in pixels, of the square pictures the model is given, for a model that takes pictures of any size.
 */
export type Size = number | null;
/**
 * Seconds it is followed after it came by a name.
 */
export type TimeMax1 = number;
/**
 * Seconds between two pictures.
 */
export type Interval4 = number;
/**
 * A picture that is less like every picture taken before it than this, as cosine likeness, is taken to show another individual, which the tracker went on with: it and those after it are not kept. The model that recognises says how alike they are, and without one the pictures' model.
 */
export type SameMin = number;
/**
 * Share of the camera's picture that its box has to cover.
 */
export type AreaMin = number;
/**
 * That share for a box that touches an edge of the camera's picture; one that touches two is never kept.
 */
export type EdgeAreaMin = number;
/**
 * Share of its box that may lie inside the outlines of others on a picture that is kept; one without an outline counts with its box. A picture with more of it under another is taken and not kept: it only says whether the track still shows the same individual.
 */
export type CoveredMax = number;
/**
 * Seconds after a followed track was last seen in which a new track can go on under its name and with its pictures: a tracker may give an individual a new number. Only with a model that recognises; without one a new track is never taken for a lost one.
 */
export type LostMax = number;
/**
 * How like one of that track's pictures the new track's first picture has to be for it, as the model that recognises sees them, as cosine likeness. It asks more than `same_min`: a track says by itself that it is still the same individual, and a new one beside it does not.
 */
export type LostSameMin = number;
/**
 * How far from where the track was last seen such a new track may appear, between their boxes' centres, as a share of the picture's diagonal.
 */
export type LostDistanceMax = number;
/**
 * Seconds out of sight after which the following ends.
 */
export type EndAway = number;
/**
 * A picture is kept when it is less like every picture kept under its name than this, as cosine likeness, so the pictures of a name differ.
 */
export type AlikeMax = number;

export interface Config {
	$schema?: $Schema;
	detectors: Detectors;
	onnx?: OnnxConfig;
	health?: HealthcheckConfig | null;
	individuals?: IndividualsConfig | null;
}
export interface DetectorConfig {
	detection: SourceConfig;
	yolo?: YoloConfig | null;
	classifier?: Classifier;
	verifier?: VerifierConfig | null;
	vlm?: Vlm;
	exporters?: ExportersConfig | null;
}
export interface SourceConfig {
	source: Source;
	interval?: Interval;
	source_intervals?: SourceIntervals;
	frame_retention?: FrameRetention;
	frames_width?: FramesWidth;
	areas?: Areas;
}
/**
 * Optional per-source sampling interval overrides (seconds).
 */
export interface SourceIntervals {
	/**
	 * This interface was referenced by `SourceIntervals`'s JSON-Schema definition
	 * via the `patternProperty` "\S".
	 */
	[k: string]: number;
}
/**
 * Per source, the area a detection's box centre must lie in to count.
 */
export interface Areas {
	/**
	 * Polygon corners as x, y fractions of the picture's width and height.
	 *
	 * @minItems 3
	 *
	 * This interface was referenced by `Areas`'s JSON-Schema definition
	 * via the `patternProperty` "\S".
	 */
	[k: string]: [[number, number], [number, number], [number, number], ...[number, number][]];
}
export interface YoloConfig {
	model: Model;
	task?: Task;
	confidence?: Confidence;
	tracking?: Tracking;
	fast_tracker?: FastTracker;
	time_max?: TimeMax;
	timeout?: Timeout;
	cooldown?: Cooldown;
	include_trailing_time?: IncludeTrailingTime;
	frames_min?: FramesMin;
	imgsz?: Imgsz;
}
/**
 * Optional second-stage ONNX/TensorRT multi-label classifier run on padded crops of Stage-1 YOLO boxes.
 */
export interface ClassifierConfig {
	model: Model1;
	confidence?: Confidence1;
	padding?: Padding;
	min_box_px?: MinBoxPx;
	interval?: Interval1;
	sources?: Sources;
}
/**
 * Local post-event verification combining farmer fingerprint memory and YOLO confirmation.
 */
export interface VerifierConfig {
	fingerprint?: FingerprintConfig;
	yolo?: Yolo;
}
/**
 * Prototype cosine-similarity memory learned from farmer thumbs-up/down reviews.
 */
export interface FingerprintConfig {
	enabled?: Enabled;
	neg_threshold?: NegThreshold;
	pos_threshold?: PosThreshold;
	margin?: Margin;
	same_camera_bonus?: SameCameraBonus;
}
/**
 * Verify completed classifier events on peak frames using a specialist YOLO model.
 */
export interface YoloVerifierRule {
	model: Model2;
	classes?: Classes;
	confirm_classes?: ConfirmClasses;
	confidence?: Confidence2;
	imgsz?: Imgsz1;
	max_frames?: MaxFrames;
	min_hits?: MinHits;
	high_confidence?: HighConfidence;
	overlap_padding?: OverlapPadding;
	allow_anywhere?: AllowAnywhere;
}
export interface VLMConfig {
	prompt: Prompt;
	model?: Model3;
	key?: Key;
	url?: Url;
	headers?: Headers;
	strategy?: Strategy;
	crop_padding?: CropPadding;
	timeout?: Timeout1;
	attempts?: Attempts;
}
export interface Headers {
	[k: string]: string;
}
export interface ExportersConfig {
	disk?: Disk;
	telegram?: Telegram;
	webhook?: Webhook;
}
export interface DiskConfig {
	confidence?: Confidence3;
	crop_padding?: CropPadding1;
	export_rejected?: ExportRejected;
	directory?: Directory;
	strategy?: Strategy1;
}
export interface TelegramConfig {
	confidence?: Confidence4;
	crop_padding?: CropPadding2;
	export_rejected?: ExportRejected1;
	include_image?: IncludeImage;
	include_plot?: IncludePlot;
	include_crop?: IncludeCrop;
	include_video?: IncludeVideo;
	video_width?: VideoWidth;
	video_crf?: VideoCrf;
	token: Token;
	chat: Chat;
	alert_every?: AlertEvery;
	/**
	 * Alerts in this period arrive without sound.
	 */
	quiet?: QuietHours | null;
	timeout?: Timeout2;
}
/**
 * A daily period, in this computer's local time; it may run past midnight.
 */
export interface QuietHours {
	start: Start;
	end: End;
}
export interface WebhookConfig {
	url: Url1;
	method?: Method;
	timeout?: Timeout3;
	headers?: Headers1;
	body?: Body;
	confidence?: Confidence5;
	crop_padding?: CropPadding3;
	export_rejected?: ExportRejected2;
	include_image?: IncludeImage1;
	include_plot?: IncludePlot1;
	include_crop?: IncludeCrop1;
	include_video?: IncludeVideo1;
	video_width?: VideoWidth1;
	video_crf?: VideoCrf1;
	token?: Token1;
	data_type?: DataType;
	data_max?: DataMax;
}
export interface OnnxConfig {
	provider?: Provider;
	winml?: Winml;
	opset?: Opset;
}
export interface HealthcheckConfig {
	url: Url2;
	method?: Method1;
	timeout?: Timeout4;
	headers?: Headers2;
	body?: Body1;
	interval?: Interval2;
}
/**
 * Follow individuals of tracked classes and say who each is, in every detector.
 */
export interface IndividualsConfig {
	model?: Model4;
	labels: Labels;
	precision?: Precision;
	providers?: ProvidersConfig;
	pictures: PicturesConfig;
}
/**
 * What else says who an individual is: a place that knows who is there, or the name it carries on itself.
 */
export interface ProvidersConfig {
	/**
	 * Name the individuals that leave a place where Agrigate's farm service says who is.
	 */
	agrigate?: AgrigateConfig | null;
	readers?: Readers;
	/**
	 * When an individual has left a provider's place and gets the name the provider gave there. Required together with `finding` when naming individuals at places.
	 */
	departure?: DepartureConfig | null;
	/**
	 * How the point where an individual comes out of a provider's place is found on a camera whose exit is set to 'auto'. Required together with `departure` when naming individuals at places.
	 */
	finding?: FindingConfig | null;
}
/**
 * Agrigate's farm service, which reads who is at a place from the farm's
 * own systems, such as its milking robots.
 */
export interface AgrigateConfig {
	url?: Url3;
	token?: Token2;
	exits?: Exits;
}
/**
 * Per camera source, the places watched on that camera and where an individual comes out of each: a point as x, y fractions of the picture's width and height, or 'auto' to find that point by itself (`providers.finding`). Only places listed here are watched on a camera. The individual first seen with its outline over the exit point gets the place's name for it.
 */
export interface Exits {
	/**
	 * This interface was referenced by `Exits`'s JSON-Schema definition
	 * via the `patternProperty` "\S".
	 */
	[k: string]: {
		/**
		 * This interface was referenced by `undefined`'s JSON-Schema definition
		 * via the `patternProperty` "\S".
		 */
		[k: string]: [number, number] | 'auto';
	};
}
/**
 * Read the name each individual carries on itself, such as the number on its tag, and name it so; each reader by a name of its own, such as ear-tag, under which it names.
 */
export interface Readers {
	[k: string]: ReaderConfig;
}
/**
 * Read the name an individual carries on itself in characters, such as
 * the number on the tag it wears, which is then its name.
 *
 * This interface was referenced by `Readers`'s JSON-Schema definition
 * via the `patternProperty` "^[a-z][a-z0-9-]*$".
 */
export interface ReaderConfig {
	finder: Finder;
	lines?: Lines;
	reader: Reader;
	characters?: Characters;
	pattern?: Pattern;
	interval: Interval3;
	height_min: HeightMin;
	finder_confidence: FinderConfidence;
	lines_confidence: LinesConfidence;
	margin: Margin1;
	line_margin: LineMargin;
	confidence: Confidence6;
	reads_min: ReadsMin;
	kept_max: KeptMax;
	herd?: Herd;
	whole_picture?: WholePicture;
	cameras?: Cameras;
}
/**
 * When an individual has come out of a place where an identity provider
 * says who is, and whether the provider's word is about it.
 */
export interface DepartureConfig {
	inside_min: InsideMin;
	named_max: NamedMax;
	appeared_max: AppearedMax;
	early_max: EarlyMax;
	repeat_max: RepeatMax;
}
/**
 * How the point where an individual comes out of a place is found, on a
 * camera whose exit for that place is set to `"auto"`: there the individuals
 * a place lets out are first seen, time and again, and seldom anyone else.
 */
export interface FindingConfig {
	columns: Columns;
	rows: Rows;
	before: Before;
	after: After;
	waited_max: WaitedMax;
	lived_min: LivedMin;
	let_out_min: LetOutMin;
	share_min: ShareMin;
	contrast_min: ContrastMin;
	recent_min: RecentMin;
	recent_max: RecentMax;
	found_min: FoundMin;
	moved_max: MovedMax;
}
/**
 * Which pictures are kept of an individual that came by a name, and the model that says how alike two of them are.
 */
export interface PicturesConfig {
	model: Model5;
	size?: Size;
	visit: VisitConfig;
	alike_max: AlikeMax;
}
/**
 * Which pictures are taken of an individual while it is followed, after
 * it came by a name.
 */
export interface VisitConfig {
	time_max: TimeMax1;
	interval: Interval4;
	same_min: SameMin;
	area_min: AreaMin;
	edge_area_min: EdgeAreaMin;
	covered_max: CoveredMax;
	lost_max: LostMax;
	lost_same_min: LostSameMin;
	lost_distance_max: LostDistanceMax;
	end_away: EndAway;
}
