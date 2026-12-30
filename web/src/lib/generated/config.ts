/** Generated from config/config.schema.json. Run pnpm schema:generate; do not edit. */

export type JsonValue = unknown;

/**
 * All that a person sets. What only the web application uses, such as names
 * and presets, is here too, so that nothing has to be kept in step.
 */
export interface Config {
	$schema?: string | null;
	/**
	 * Language of the web application, such as nl.
	 */
	language?: string | null;
	/**
	 * Every camera by its ID, whether or not a detector watches it.
	 */
	cameras: {
		[k: string]: CameraConfig;
	};
	detectors: {
		[k: string]: DetectorConfig;
	};
	/**
	 * Who detectors can alert (`exporters.telegram`).
	 */
	recipients?: {
		[k: string]: RecipientConfig;
	};
	alarm?: AlarmConfig | null;
	/**
	 * Whom detectors can ask about an event (`vlm`).
	 */
	ai_connections?: {
		[k: string]: AiConnectionConfig;
	};
	providers?: ProvidersConfig;
	/**
	 * Per kind of individual, such as cow, how to follow those on the cameras of every detector that tracks and outlines them, and say who each is. A name belongs to a kind: cow 412 is not goat 412.
	 */
	individuals?: {
		[k: string]: IndividualsConfig;
	};
	onnx?: OnnxConfig;
	health?: HealthcheckConfig | null;
}
/**
 * A camera. Its recordings, the names given on it and whatever is found
 * out about it are kept under its ID, so they stay with it when its address
 * changes.
 */
export interface CameraConfig {
	name?: string | null;
	/**
	 * Its stream address or the index of a camera on this computer, or an image or video file.
	 */
	source: string;
	/**
	 * Per identity provider, the places it knows that this camera sees individuals come out of, and where: a point as x, y fractions of the picture's width and height, or 'auto' to find that point by itself (`individuals.places.finding`). The individual first seen with its outline over that point gets the name that the provider gave it at the place.
	 */
	exits?: {
		[k: string]: {
			[k: string]: [number, number] | 'auto';
		};
	};
	/**
	 * The readers (`individuals.readers`) that read this camera's pictures. The models of one that reads no camera are not opened.
	 */
	readers?: string[];
	onvif?: OnvifConfig | null;
	device?: DeviceConfig | null;
}
/**
 * Where a camera answers ONVIF, the language most cameras tell their
 * stream addresses in.
 */
export interface OnvifConfig {
	/**
	 * Without login details.
	 */
	address: string;
	/**
	 * The token of the stream profile that was chosen.
	 */
	profile?: string | null;
}
/**
 * What tells a camera apart from others when its address changes.
 */
export interface DeviceConfig {
	mac?: string | null;
	/**
	 * The serial number it gives over ONVIF.
	 */
	serial?: string | null;
}
export interface DetectorConfig {
	name?: string | null;
	preset?: DetectorPresetConfig | null;
	/**
	 * The kind of individual it is about, such as cow. Its recordings and webhooks say so.
	 */
	kind?: string | null;
	/**
	 * What a message on Telegram tells of an individual, and of each that a doubtful one resembles, in this order: IDs of the connected system, such as inseminated. What that system does not know is left out.
	 */
	facts?: string[];
	/**
	 * The cameras it watches, by their IDs.
	 */
	cameras: {
		[k: string]: WatchedConfig;
	};
	/**
	 * Classes of its model that it does not look for. What a preset has here is only how a detector begins: a person chooses.
	 */
	classes_off?: string[];
	detection?: DetectionConfig;
	yolo?: YoloConfig | null;
	dino?: DinoConfig | null;
	vlm?: VLMConfig | VLMConfig[] | null;
	exporters?: ExportersConfig | null;
}
export interface DetectorPresetConfig {
	id: string;
	/**
	 * The preset's mode, such as low-power.
	 */
	mode?: string | null;
	/**
	 * Names the settings that the preset gave.
	 */
	version: string;
	/**
	 * Take the preset's newer settings by itself.
	 */
	auto_update?: boolean;
	/**
	 * What the preset gave for each detection setting that was changed since, or null where it gave nothing. The web application notes it and leaves those settings as they are when the preset changes.
	 */
	original?: {
		[k: string]: JsonValue;
	};
	/**
	 * What the preset gave for Telegram alerts. The web application notes it to tell what was changed in an alert since.
	 */
	telegram?: {
		[k: string]: JsonValue;
	};
}
/**
 * How a detector watches one of its cameras.
 */
export interface WatchedConfig {
	/**
	 * The part of the picture that a detection's box centre must lie in to count.
	 */
	area?: [[number, number], [number, number], [number, number], ...[number, number][]] | null;
}
export interface DetectionConfig {
	interval?: number;
	frame_retention?: number;
	frames_width?: number;
}
export interface YoloConfig {
	model: string;
	task?: 'detect' | 'segment';
	confidence?:
		| number
		| {
				[k: string]: number;
		  };
	/**
	 * Follow every class, or say per class: a class set to true is followed for the live view and identities and starts no events, and the other classes start events without being followed.
	 */
	tracking?:
		| boolean
		| {
				[k: string]: boolean;
		  };
	/**
	 * One value, or a value per class; a class left out has the default. Classes with different values make events of their own.
	 */
	time_max?:
		| number
		| {
				[k: string]: number;
		  };
	/**
	 * One value, or a value per class; a class left out has the default. Classes with different values make events of their own.
	 */
	timeout?:
		| number
		| {
				[k: string]: number;
		  };
	cooldown?:
		| number
		| {
				[k: string]: number;
		  };
	individual_cooldown?: IndividualCooldownConfig | null;
	include_trailing_time?: number;
	/**
	 * One value, or a value per class; a class left out has the default. Classes with different values make events of their own.
	 */
	frames_min?:
		| number
		| {
				[k: string]: number;
		  };
	/**
	 * Seconds between the pictures that an event is made of, for what goes on for long; with 0, all of them. One value, or a value per class; a class left out has the default. Classes with different values make events of their own.
	 */
	frames_interval?:
		| number
		| {
				[k: string]: number;
		  };
	imgsz?: number;
	contains?: ContainsConfig | null;
}
/**
 * How long nobody is alerted again of a step of an individual whose name is
 * known. Its recordings go on.
 */
export interface IndividualCooldownConfig {
	seconds?: number;
	/**
	 * The classes that say the same of an individual, step by step, such as a water bag and the legs of a calf. A class in no step alerts as it does for one that has no name.
	 */
	steps: string[][];
}
/**
 * What another model must find inside a box for the box to count, such as the
 * two animals of a mounting. It only looks at a picture that has a box.
 */
export interface ContainsConfig {
	/**
	 * A segmentation model: what it finds is measured by its outline.
	 */
	model: string;
	/**
	 * As of `yolo`: a map selects only those classes.
	 */
	confidence:
		| number
		| {
				[k: string]: number;
		  };
	/**
	 * How many it must find in a box.
	 */
	count_min: number;
	/**
	 * The share of the box that each of them must fill at least.
	 */
	share_min: number;
	imgsz?: number;
}
/**
 * Check an event's boxes locally with an image model, before any VLM.
 *
 * A model trained on the detector's classes judges the boxes by itself. Any
 * model's embeddings compare them with previous manual reviews from the same
 * camera and recordings folder.
 */
export interface DinoConfig {
	model: string;
	size?: number;
	mode?: 'observe' | 'filter';
	/**
	 * The model's score from which a box counts as real, for every class it shares with the detector or per class. A class left out of a map is not judged.
	 */
	confidence?:
		| number
		| {
				[k: string]: number;
		  };
	examples_min?: number;
	similarity_min?: number;
	margin_min?: number;
}
/**
 * A question to an AI model about an event, whose answer decides whether
 * the event counts.
 */
export interface VLMConfig {
	/**
	 * Whom to ask: one of `ai_connections`. Without one the question waits and nothing is asked.
	 */
	connection?: string | null;
	prompt: string;
	/**
	 * Asked only about an event with one of these classes, instead of the questions that name none.
	 */
	classes?: string[];
	strategy?: 'IMAGE' | 'VIDEO';
	crop_padding?: number;
	timeout?: number;
	attempts?: number;
}
export interface ExportersConfig {
	disk?: DiskConfig | DiskConfig[] | null;
	telegram?: TelegramConfig | TelegramConfig[] | null;
	/**
	 * Ring the phones that listen to the `alarm`.
	 */
	alarm?: boolean;
	webhook?: WebhookConfig | WebhookConfig[] | null;
}
export interface DiskConfig {
	confidence?:
		| number
		| {
				[k: string]: number;
		  }
		| null;
	crop_padding?: number;
	export_rejected?: boolean;
	/**
	 * Single category directory name under detections/.
	 */
	directory?: string | null;
	strategy?: 'ALL' | 'BEST';
}
export interface TelegramConfig {
	confidence?:
		| number
		| {
				[k: string]: number;
		  }
		| null;
	crop_padding?: number;
	export_rejected?: boolean;
	include_image?: boolean;
	include_plot?: boolean;
	include_crop?: boolean;
	include_video?: boolean;
	video_width?: number | null;
	video_crf?: number;
	/**
	 * Whom to alert: one of `recipients`.
	 */
	recipient: string;
	alert_every?: number;
	timeout?: number;
}
export interface WebhookConfig {
	url: string;
	method?: 'GET' | 'POST' | 'PUT' | 'PATCH' | 'DELETE' | 'HEAD';
	timeout?: number;
	headers?: {
		[k: string]: string;
	} | null;
	body?: string | null;
	confidence?:
		| number
		| {
				[k: string]: number;
		  }
		| null;
	crop_padding?: number;
	export_rejected?: boolean;
	include_image?: boolean;
	include_plot?: boolean;
	include_crop?: boolean;
	include_video?: boolean;
	video_width?: number | null;
	video_crf?: number;
	token?: string | null;
	/**
	 * binary: form fields and files; base64: JSON; none: no content; file: the first chosen picture or video as the whole body, or `body` without one.
	 */
	data_type?: 'binary' | 'base64' | 'none' | 'file';
	data_max?: number | null;
}
/**
 * A person, group or channel on Telegram, and the bot that writes to it.
 */
export interface RecipientConfig {
	name?: string | null;
	/**
	 * The bot's token.
	 */
	token: string;
	chat: string;
	/**
	 * Alerts in this period arrive without sound.
	 */
	quiet?: QuietHours | null;
}
/**
 * A daily period, in this computer's local time; it may run past midnight.
 */
export interface QuietHours {
	start: string;
	end: string;
}
/**
 * The alarm that a detector can ring on phones, through ntfy.
 */
export interface AlarmConfig {
	/**
	 * The ntfy topic the phones listen to. Whoever knows it can read and ring the alarm.
	 */
	topic: string;
	/**
	 * Also tell the phones, without ringing them, when a camera is no longer watched.
	 */
	outages?: boolean;
}
/**
 * An AI model that can be asked about an event, and how to reach it.
 */
export interface AiConnectionConfig {
	name?: string | null;
	/**
	 * The service and the name of the model there, such as "gemini/gemini-3.8-flash", or several to try in this order.
	 */
	model: string | [string, ...string[]];
	/**
	 * The provider's API key; none for a service that asks for none.
	 */
	key?: string | null;
	/**
	 * Where the service answers, for one that the model's name does not begin with: any that takes chat completions as OpenAI does.
	 */
	url?: string | null;
	headers?: {
		[k: string]: string;
	};
}
/**
 * What else knows the individuals, such as who is at the places marked on a camera (`exits`). It takes the web application.
 */
export interface ProvidersConfig {
	agrigate?: AgrigateConfig | null;
}
/**
 * Agrigate, which reads who is at a place from a farm's own systems, such
 * as its milking robots, and knows the cows of its herd.
 */
export interface AgrigateConfig {
	/**
	 * Where it answers.
	 */
	url: string;
	/**
	 * Its token, when it asks for one.
	 */
	token?: string | null;
}
/**
 * Follow individuals of tracked classes and say who each is, in every detector.
 */
export interface IndividualsConfig {
	preset?: IdentityPresetConfig | null;
	/**
	 * ONNX embedding model that recognises individuals, as a path or an http(s) URL ending in .onnx. Without one, an individual has the name a person or a provider gave it for as long as it is tracked.
	 */
	model?: string | null;
	/**
	 * Detection classes whose tracked objects are individuals. An object of any of them has the first one, so the classes that a model takes such an individual for by mistake can follow it.
	 */
	labels: string | string[];
	/**
	 * Share of names that must be right when the installation sets its naming threshold from its own named sightings.
	 */
	precision?: number;
	/**
	 * Go on with an individual from one camera to another where both see the same floor, which is found by itself.
	 */
	floor?: FloorConfig | null;
	/**
	 * Name the individuals that come out of the places marked on a camera (`exits`), where an identity provider says who is. Without it nobody is named there.
	 */
	places?: PlacesConfig | null;
	/**
	 * Read the name each individual carries on itself, such as the number on its tag, and name it so, on the cameras that ask for it (`readers`); each reader by a name of its own, such as ear-tag, under which it names.
	 */
	readers?: {
		[k: string]: ReaderConfig;
	};
	pictures: PicturesConfig;
}
export interface IdentityPresetConfig {
	id: string;
	/**
	 * The preset's mode, such as low-power.
	 */
	mode?: string | null;
	/**
	 * Names the settings that the preset gave.
	 */
	version: string;
	/**
	 * Take the preset's newer settings by itself.
	 */
	auto_update?: boolean;
	/**
	 * The detector that the preset brought with it.
	 */
	detector?: string | null;
}
/**
 * When tracks on two cameras that both see the same floor show the same
 * individual: they are at the same places there, and look alike. Where that
 * floor lies in the two pictures is found from the tracks that look most
 * alike.
 */
export interface FloorConfig {
	/**
	 * How far from the one a track on the other camera may be to be at the same place, in sizes of its box: the square root of its area.
	 */
	near_max: number;
	/**
	 * How sure it must be that two tracks are the same individual, and how much surer than of anyone else either may be. One place where they are together adds at most 2, and what they look like at most 6.
	 */
	sure_min: number;
	/**
	 * How large an individual is on a camera's picture, in metres: the square root of the area of its box. The map of the floor is drawn to this scale.
	 */
	size: number;
}
/**
 * How an individual gets the name that an identity provider gave it at a
 * place, such as a milking robot, as it comes out of there.
 */
export interface PlacesConfig {
	departure: DepartureConfig;
	finding: FindingConfig;
}
/**
 * When an individual has come out of a place where an identity provider
 * says who is, and whether the provider's word is about it.
 */
export interface DepartureConfig {
	/**
	 * Seconds a track must still be followed after its outline came over the exit before it counts as having come out.
	 */
	inside_min: number;
	/**
	 * Seconds before it came over the exit from which the provider's word counts.
	 */
	named_max: number;
	/**
	 * Seconds after it was first seen within which one whose box stays over the exit until its outline reaches it counts as first seen there; an individual that steps out is often first seen just beside it or momentarily split by gate bars.
	 */
	appeared_max: number;
	/**
	 * Seconds one that came out waits for the place to say that it let it out; the camera may see it leave before the place says so.
	 */
	early_max: number;
	/**
	 * Seconds within which another refusal of the same individual cancels the previous refused track's naming and pictures, since it never left the place.
	 */
	repeat_max: number;
}
/**
 * How the point where an individual comes out of a place is found, on a
 * camera whose exit for that place is set to `"auto"`: there the individuals
 * a place lets out are first seen, time and again, and seldom anyone else.
 */
export interface FindingConfig {
	/**
	 * The picture is laid out in this many columns of cells; an individual first seen counts in the cells it was in until it had been followed for `lived_min`, and in the eight around each.
	 */
	columns: number;
	/**
	 * And in this many rows.
	 */
	rows: number;
	/**
	 * Seconds before the place lets an individual out from which one first seen may be it; the camera may see it leave before the place says so.
	 */
	before: number;
	/**
	 * Seconds after the place identifies the next until which one first seen may be the one it let out.
	 */
	after: number;
	/**
	 * Seconds after it let one out until which that one may be first seen, where the place identifies no next one sooner.
	 */
	waited_max: number;
	/**
	 * Seconds a track must be followed to count as an individual first seen.
	 */
	lived_min: number;
	/**
	 * How many individuals the place must have let out before its exit is looked for.
	 */
	let_out_min: number;
	/**
	 * An exit's cell had an individual first seen in at least this share of the times the place let one out.
	 */
	share_min: number;
	/**
	 * And individuals are first seen there at least this many times as often in those times as in the rest of the time.
	 */
	contrast_min: number;
	/**
	 * The exit is looked for among the last this many that the place let out: a camera that saw none of them come out for a night finds it the next day all the same.
	 */
	recent_max: number;
	/**
	 * How many times in a row, each after the place let another one out, the exit must be found before it counts.
	 */
	found_min: number;
	/**
	 * And it lies at most this far from where it was found the time before, as a fraction of the picture's width and height.
	 */
	moved_max: number;
}
/**
 * Read the name an individual carries on itself in characters, such as
 * the number on the tag it wears, which is then its name.
 */
export interface ReaderConfig {
	/**
	 * Text detector of Ultralytics that finds the words in a camera's picture, such as yolo26m-text.pt, as a path or an http(s) URL ending in .pt.
	 */
	finder: string;
	/**
	 * Recognition model of PP-OCR that reads a word, such as PP-OCRv6_medium_rec.onnx, as a path or an http(s) URL ending in .onnx.
	 */
	reader: string;
	/**
	 * Pixels of its longer side at which a picture is shown to the finder.
	 */
	size: number;
	/**
	 * Regular expression that the whole of a read has to match to count; its first group, when it has one, is the name, so (\d{4})\d? takes four digits and leaves out a check digit after them. Every read counts unless given.
	 */
	pattern?: string | null;
	/**
	 * Seconds between two looks at a camera's picture.
	 */
	interval: number;
	/**
	 * Pixels high the characters of a word have to stand in the picture; smaller ones read as noise.
	 */
	height_min: number;
	/**
	 * How far outside an individual's outline a word may be and still hang on it, in heights of the word: a tag hangs from an ear, and an outline may leave it out. Every other individual's outline has to be more than this further from the word.
	 */
	reach: number;
	/**
	 * How long an individual is at most in the picture, in heights of the word it wears. Close to the camera its head and body may have an outline each; those near a word that are together no longer than this are of one individual, which the word then names. Outlines near a word are of different individuals unless given.
	 */
	length_max?: number | null;
	/**
	 * How sure the finder must be of a word.
	 */
	finder_confidence: number;
	/**
	 * How sure the reader must be of the character of a name it is least sure of, for the read to count.
	 */
	confidence: number;
	/**
	 * Pictures a name must be read on so, somewhere else on each, to be the individual's name: what a camera writes in its picture never moves.
	 */
	reads_min: number;
	/**
	 * The tallest words read on a track that are kept as pictures, to train a reader with.
	 */
	kept_max: number;
}
/**
 * Which pictures are kept of an individual that came by a name, and the model that says how alike two of them are.
 */
export interface PicturesConfig {
	/**
	 * ONNX embedding model that says how alike two pictures are, as a path or an http(s) URL ending in .onnx. It need not know the individuals; the numbers below belong to it.
	 */
	model: string;
	/**
	 * Side, in pixels, of the square pictures the model is given, for a model that takes pictures of any size.
	 */
	size?: number | null;
	visit: VisitConfig;
	/**
	 * A picture is kept when it is less like every picture kept under its name than this, as cosine likeness, so the pictures of a name differ.
	 */
	alike_max: number;
}
/**
 * Which pictures are taken of an individual while it is followed, after
 * it came by a name.
 */
export interface VisitConfig {
	/**
	 * Seconds it is followed after it came by a name.
	 */
	time_max: number;
	/**
	 * Seconds between two pictures.
	 */
	interval: number;
	/**
	 * A picture that is less like every picture taken before it than this, as cosine likeness, is taken to show another individual, which the tracker went on with: it and those after it are not kept. The model that recognises says how alike they are, and without one the pictures' model.
	 */
	same_min: number;
	/**
	 * Share of the camera's picture that its box has to cover.
	 */
	area_min: number;
	/**
	 * That share for a box that touches an edge of the camera's picture; one that touches two is never kept.
	 */
	edge_area_min: number;
	/**
	 * Share of its box that may lie inside the outlines of others on a picture; one without an outline counts with its box.
	 */
	covered_max: number;
	/**
	 * Seconds after a track was lost in which a new one may be taken to show the same individual, with its name and its pictures: a tracker may give an individual a new number. Only with a model that recognises.
	 */
	lost_max: number;
	/**
	 * How alike the most alike pictures of the two have to be for it, as the model that recognises sees them, as cosine likeness. It asks more than `same_min`: a track says by itself that it is still the same individual, and a new one does not. A tracker's number that moved to another individual is taken to be on a neighbour from this likeness on.
	 */
	lost_same_min: number;
	/**
	 * How far from where the one was lost the other may appear, between their boxes' centres, as a share of the picture's diagonal.
	 */
	lost_distance_max: number;
	/**
	 * Seconds out of sight after which the following ends.
	 */
	end_away: number;
}
export interface OnnxConfig {
	provider?: string | null;
	winml?: boolean;
	opset?: number;
}
export interface HealthcheckConfig {
	url: string;
	method?: 'GET' | 'POST' | 'PUT' | 'PATCH' | 'DELETE' | 'HEAD';
	timeout?: number;
	headers?: {
		[k: string]: string;
	} | null;
	body?: string | null;
	interval?: number;
}
