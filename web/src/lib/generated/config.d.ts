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
export type TimeMax = number;
export type Timeout = number;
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
export type FramesMin = number;
export type Imgsz = number;
export type Vlm = VLMConfig | VLMConfig[] | null;
export type Prompt = string;
export type Model1 = string | string[];
export type Key = string | null;
export type Url = string | null;
export type Strategy = 'IMAGE' | 'VIDEO';
export type CropPadding = number;
export type Timeout1 = number;
export type Attempts = number;
export type Disk = DiskConfig | DiskConfig[] | null;
export type Confidence1 =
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
export type Confidence2 =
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
export type Interval1 = number;
/**
 * ONNX embedding model that recognises individuals, as a path or an http(s) URL ending in .onnx. Without one, an individual has the name a person or a provider gave it for as long as it is tracked.
 */
export type Model2 = string | null;
/**
 * Detection classes whose tracked objects are individuals.
 */
export type Labels = string | string[];
/**
 * Share of names that must be right when the installation sets its naming threshold from its own named sightings.
 */
export type Precision = number;
/**
 * The latest sightings kept of a name that new pictures are compared against.
 */
export type ComparedMax = number;
/**
 * ONNX model that finds a picture's keypoints, as a path or an http(s) URL ending in .onnx.
 */
export type Keypoints = string;
/**
 * ONNX model that matches two pictures' keypoints, as a path or an http(s) URL ending in .onnx.
 */
export type Matcher = string;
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
 * ONNX model that finds the lines of text on what was found, as a path or an http(s) URL ending in .onnx.
 */
export type Lines = string;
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
export type Interval2 = number;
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
export type Margin = number;
/**
 * Share of its size kept around a line of text.
 */
export type LineMargin = number;
/**
 * How sure the reader must be of the character of a name it is least sure of, for the read to count.
 */
export type Confidence4 = number;
/**
 * Pictures a name must be read on so, to be the individual's name.
 */
export type ReadsMin = number;
/**
 * The tallest finds of a track that are kept as pictures, to train a reader with.
 */
export type KeptMax = number;
/**
 * Seconds its box centre must have been inside the place.
 */
export type InsideMin = number;
/**
 * Seconds it must then have been outside the place, to have left it; shorter is a box that flickers at the edge.
 */
export type OutsideMin = number;
/**
 * Seconds before it was last inside by which the provider must have spoken; who is named just then is the next one coming in.
 */
export type NamedMin = number;
/**
 * Seconds before it was last inside from which the provider's word counts.
 */
export type NamedMax = number;
/**
 * Seconds without its box after which another individual no longer counts as inside the place.
 */
export type UnseenMax = number;
/**
 * Seconds it is followed after it came by a name.
 */
export type TimeMax1 = number;
/**
 * Pictures taken in that time at most; they end the following.
 */
export type CountMax = number;
/**
 * Seconds between two pictures at least.
 */
export type Interval3 = number;
/**
 * How far its box has to move for the next picture, as a share of the camera picture's diagonal, unless it turned.
 */
export type MovedMin = number;
/**
 * How much its box's width to height has to change for the next picture, as a logarithm, unless it moved.
 */
export type TurnedMin = number;
/**
 * Share of the camera's picture that its box has to cover.
 */
export type AreaMin = number;
/**
 * That share for a box that touches an edge of the camera's picture; one that touches two is never kept.
 */
export type EdgeAreaMin = number;
/**
 * Share of its box that may lie under another box on a picture.
 */
export type CoveredMax = number;
/**
 * Share of its box under another box at which the following ends, since a tracker may then go on with the other individual.
 */
export type EndCovered = number;
/**
 * Seconds out of sight after which the following ends.
 */
export type EndAway = number;
/**
 * Pictures kept of one name in a day at most, in daylight, and as many in infrared light.
 */
export type CountMax1 = number;
/**
 * Of those, pictures of its left side at most, and as many of its right side.
 */
export type SideMax = number;
/**
 * A camera's picture is in infrared light when its mean colour saturation, of 255, is under this.
 */
export type InfraredSaturation = number;
/**
 * Seconds over which the way an individual walks tells the side it shows.
 */
export type WalkingTime = number;
/**
 * How far its box has to go in that time, and again in the time before it, as a share of the camera picture's diagonal, to count as walking.
 */
export type WalkingMin = number;
/**
 * With a model: how much more a picture has to be like a kept picture of one side than like any of the other side, as cosine likeness, to be given that picture's view.
 */
export type Margin1 = number;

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
	vlm?: Vlm;
	exporters?: ExportersConfig | null;
}
export interface SourceConfig {
	source: Source;
	interval?: Interval;
	frame_retention?: FrameRetention;
	frames_width?: FramesWidth;
	areas?: Areas;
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
	time_max?: TimeMax;
	timeout?: Timeout;
	cooldown?: Cooldown;
	include_trailing_time?: IncludeTrailingTime;
	frames_min?: FramesMin;
	imgsz?: Imgsz;
}
export interface VLMConfig {
	prompt: Prompt;
	model?: Model1;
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
	confidence?: Confidence1;
	crop_padding?: CropPadding1;
	export_rejected?: ExportRejected;
	directory?: Directory;
	strategy?: Strategy1;
}
export interface TelegramConfig {
	confidence?: Confidence2;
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
	confidence?: Confidence3;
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
	interval?: Interval1;
}
/**
 * Follow individuals of tracked classes and say who each is, in every detector.
 */
export interface IndividualsConfig {
	model?: Model2;
	labels: Labels;
	precision?: Precision;
	compared_max: ComparedMax;
	/**
	 * Also compare coat details; needs pictures of individuals a few hundred pixels across.
	 */
	coat?: CoatConfig | null;
	providers: ProvidersConfig;
	pictures: PicturesConfig;
}
/**
 * Compare the coat details of a track and the individuals it resembles most.
 */
export interface CoatConfig {
	keypoints: Keypoints;
	matcher: Matcher;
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
	departure: DepartureConfig;
}
/**
 * Agrigate's farm service, which reads who is at a place from the farm's
 * own systems, such as its milking robots.
 */
export interface AgrigateConfig {
	url?: Url3;
	token?: Token2;
	places?: Places;
}
/**
 * Per camera source, the area in its picture of each place where the farm service says who is, such as a milking robot, by the name or ID the service gives the place. An individual that a detector tracks and outlines there gets the place's name for her as she leaves.
 */
export interface Places {
	/**
	 * This interface was referenced by `Places`'s JSON-Schema definition
	 * via the `patternProperty` "\S".
	 */
	[k: string]: {
		/**
		 * Polygon corners as x, y fractions of the picture's width and height.
		 *
		 * @minItems 3
		 *
		 * This interface was referenced by `undefined`'s JSON-Schema definition
		 * via the `patternProperty` "\S".
		 */
		[k: string]: [[number, number], [number, number], [number, number], ...[number, number][]];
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
	lines: Lines;
	reader: Reader;
	characters?: Characters;
	pattern?: Pattern;
	interval: Interval2;
	height_min: HeightMin;
	finder_confidence: FinderConfidence;
	lines_confidence: LinesConfidence;
	margin: Margin;
	line_margin: LineMargin;
	confidence: Confidence4;
	reads_min: ReadsMin;
	kept_max: KeptMax;
}
/**
 * When an individual has left a provider's place and gets the name the provider gave there.
 */
export interface DepartureConfig {
	inside_min: InsideMin;
	outside_min: OutsideMin;
	named_min: NamedMin;
	named_max: NamedMax;
	unseen_max: UnseenMax;
}
/**
 * Which pictures are kept of an individual that came by a name, and how each is told to show its left or its right side.
 */
export interface PicturesConfig {
	visit: VisitConfig;
	day: DayConfig;
	views: ViewsConfig;
}
/**
 * Which pictures are taken of an individual while it is followed, after
 * it came by a name.
 */
export interface VisitConfig {
	time_max: TimeMax1;
	count_max: CountMax;
	interval: Interval3;
	moved_min: MovedMin;
	turned_min: TurnedMin;
	area_min: AreaMin;
	edge_area_min: EdgeAreaMin;
	covered_max: CoveredMax;
	end_covered: EndCovered;
	end_away: EndAway;
}
/**
 * How many of those pictures a name keeps of one day.
 */
export interface DayConfig {
	count_max: CountMax1;
	side_max: SideMax;
	infrared_saturation: InfraredSaturation;
}
/**
 * How a picture is told to show an individual's front, left side and so on.
 */
export interface ViewsConfig {
	walking_time: WalkingTime;
	walking_min: WalkingMin;
	margin: Margin1;
}
