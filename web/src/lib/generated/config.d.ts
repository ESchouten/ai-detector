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
 * Seconds its box centre must have been inside the place. For a place with an exit, seconds it must still be followed after its box came over the exit, where it has then come out.
 */
export type InsideMin = number;
/**
 * Seconds it must then have been outside the place, to have left it; shorter is a box that flickers at the edge. Not for a place with an exit.
 */
export type OutsideMin = number;
/**
 * Seconds before it was last inside by which the provider must have spoken; who is named just then is the next one coming in. Not for a place with an exit, where `early_max` says how much later the provider may speak.
 */
export type NamedMin = number;
/**
 * Seconds before it was last inside, or before it came over the exit, from which the provider's word counts.
 */
export type NamedMax = number;
/**
 * Seconds without its box after which another individual no longer counts as inside the place. Not for a place with an exit.
 */
export type UnseenMax = number;
/**
 * For a place with an exit: seconds after it was first seen within which one whose box comes over the exit counts as first seen there; an individual that steps out is often first seen just beside it.
 */
export type AppearedMax = number;
/**
 * For a place with an exit: seconds one that came out waits for the place to say that it let it out; the camera may see it leave before the place says so.
 */
export type EarlyMax = number;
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
 * Each picture is laid out in this many columns of cells; an individual stands in the cell under the middle of its box's lower edge.
 */
export type Columns1 = number;
/**
 * And in this many rows.
 */
export type Rows1 = number;
/**
 * How far a track must have gone on to have taken a step, as a fraction of the picture's width and height.
 */
export type SteppedMin = number;
/**
 * Seconds apart within which a step on one camera and a step on the other were taken together.
 */
export type ApartMax = number;
/**
 * Seconds apart around which two steps are counted as not taken together, to compare with: individuals that only walk at the same times of the day step as often this far apart as together.
 */
export type Otherwise = number;
/**
 * How many steps must have been taken into a cell before it can lie on the floor both cameras see.
 */
export type StepsMin = number;
/**
 * A cell of one camera and a cell of the other lie on the same floor when at least this share of the steps into each was taken together with a step into the other or a cell beside it.
 */
export type ShareMin1 = number;
/**
 * And at least this many times as many as were taken that while apart.
 */
export type ContrastMin1 = number;
/**
 * Two cameras see the same floor once this many cells of one lie on it.
 */
export type CellsMin = number;
/**
 * A track without a name takes the name of a track on the other camera once the two have taken this many steps together on the floor both see, with nobody else of either camera there.
 */
export type TogetherMin = number;
/**
 * ONNX embedding model that says how alike two pictures are, as a path or an http(s) URL ending in .onnx. It runs on the processor and need not know the individuals; the numbers below belong to it.
 */
export type Model3 = string;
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
export type Interval3 = number;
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
	finding: FindingConfig;
	/**
	 * Give an individual the name it has on another camera of the same detector, where the two see the same floor; which floor that is, is found by itself.
	 */
	cameras?: CamerasConfig | null;
}
/**
 * Agrigate's farm service, which reads who is at a place from the farm's
 * own systems, such as its milking robots.
 */
export interface AgrigateConfig {
	url?: Url3;
	token?: Token2;
	places?: Places;
	exits?: Exits;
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
 * Per camera source, the point in its picture where an individual comes out of such a place, as x, y fractions of the picture's width and height, for a place where the camera hardly sees who stands in it. The individual whose box comes over that point gets the place's name for her, instead of the one that leaves the place's own area, which then need not be marked: without it, only an individual the camera first sees there has come out. An area, as an earlier version marked, counts as its middle. On a camera where neither is marked for a place, the point is found by itself (`providers.finding`).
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
		[k: string]:
			| [number, number]
			| [[number, number], [number, number], [number, number], ...[number, number][]];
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
	appeared_max: AppearedMax;
	early_max: EarlyMax;
}
/**
 * How the point where an individual comes out of a provider's place is found on a camera where it is not marked.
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
 * How an individual comes by the name it has on another camera of the
 * same detector: two cameras that see the same floor see the same
 * individuals walk there, step for step.
 */
export interface CamerasConfig {
	columns: Columns1;
	rows: Rows1;
	stepped_min: SteppedMin;
	apart_max: ApartMax;
	otherwise: Otherwise;
	steps_min: StepsMin;
	share_min: ShareMin1;
	contrast_min: ContrastMin1;
	cells_min: CellsMin;
	together_min: TogetherMin;
}
/**
 * Which pictures are kept of an individual that came by a name, and the model that says how alike two of them are.
 */
export interface PicturesConfig {
	model: Model3;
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
	interval: Interval3;
	same_min: SameMin;
	area_min: AreaMin;
	edge_area_min: EdgeAreaMin;
	covered_max: CoveredMax;
	lost_max: LostMax;
	lost_same_min: LostSameMin;
	lost_distance_max: LostDistanceMax;
	end_away: EndAway;
}
