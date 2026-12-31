/** Generated from config/contract.schema.json. Run pnpm schema:generate; do not edit. */

/**
 * What the detector and the web application tell each other.
 */
export interface Contract {
	recording: EventMetadata;
	review: ManualReview1;
	names: NamesFile;
	numbers: NumbersFile;
	provided: ProvidedFile;
	places: PlacesFile;
	seen: SeenFile;
	exits: ExitsFile;
	maps: MapsFile;
	sighting: SightingFile;
	reads: ReadsFile;
	status: StatusRecord;
	cameras: LiveCameras;
	picture: LivePicture;
	frame: LiveFrame;
	stop: Stop;
	watch: Watch;
	happened: Happened;
	known: Known;
	words: Words;
}
/**
 * An event as the detector tells it: metadata.json of its recording, and
 * what a webhook is sent.
 */
export interface EventMetadata {
	timestamp: string;
	event_id: string | null;
	/**
	 * None in a recording of version 1.0 and before.
	 */
	detector: string | null;
	/**
	 * The kind of individual its detector is about; None when it is about
	 * nothing in particular, and in a recording of version 1.0 and before.
	 */
	kind: string | null;
	/**
	 * None in a recording of before version 1.0.
	 */
	camera: string | null;
	validated: boolean | null;
	confidence: number;
	confidences: {
		[k: string]: number;
	};
	detections: number;
	start: string;
	end: string;
	duration: number;
	crop: CropMetadata | null;
	validation_error: string | null;
	dino: DinoReview | null;
	/**
	 * None when individuals are not recognised for this event.
	 */
	individuals: IndividualMetadata[] | null;
	individuals_error: string | null;
	/**
	 * Leaves `validated` as the validator's own result.
	 */
	review: ManualReview | null;
}
/**
 * The part of the picture with the event in it, in pixels.
 */
export interface CropMetadata {
	x1: number;
	y1: number;
	x2: number;
	y2: number;
}
/**
 * Independent advice, kept even when it did not decide delivery.
 *
 * `source` says what the decision rests on: the camera's reviewed
 * recordings, or else the model's own class scores.
 */
export interface DinoReview {
	decision: 'likely_false' | 'likely_real' | 'uncertain' | 'learning' | 'unavailable';
	filtered: boolean;
	source: ('model' | 'reviews') | null;
	label: string | null;
	positives: number;
	negatives: number;
	frames: number;
	positive_similarity: number | null;
	negative_similarity: number | null;
	rule: DinoRule | null;
	samples: DinoSample[];
}
/**
 * Identify the model and thresholds used when the event occurred.
 *
 * `confidence` holds, per class the model judges for this detector, the
 * score from which a box counts as real. It is empty for a model that only
 * gives embeddings.
 */
export interface DinoRule {
	model_key: string | null;
	mode: 'observe' | 'filter';
	confidence: {
		[k: string]: number;
	};
	examples_min: number;
	similarity_min: number;
	margin_min: number;
}
/**
 * One box of a sampled observation, timed from the start of the event.
 *
 * `scores` are the model's for the classes it judges, empty when it cannot
 * judge a box of this label. The similarities are to the camera's reviewed
 * recordings, absent when they were not compared.
 */
export interface DinoSample {
	offset_seconds: number;
	label: string;
	scores?: {
		[k: string]: number;
	};
	positive_similarity: number | null;
	negative_similarity: number | null;
}
/**
 * A tracked object of the event and the named individuals it resembles most.
 */
export interface IndividualMetadata {
	track: number;
	/**
	 * The kind of individual it is, by its ID in the settings. A recording of
	 * when there was only one leaves it out.
	 */
	kind: string;
	/**
	 * The class it was tracked as.
	 */
	label: string;
	/**
	 * The one under individuals/<kind>/sightings/ that holds this track's
	 * pictures.
	 */
	sighting: string;
	/**
	 * Set when the best candidate cleared the installation's naming threshold.
	 */
	name: string | null;
	candidates: CandidateMetadata[];
}
export interface CandidateMetadata {
	name: string;
	score: number;
}
/**
 * A person's verdict on the event, which the web application adds to its
 * metadata.json.
 */
export interface ManualReview {
	validated: boolean;
	source: 'web' | 'telegram';
	reviewed_at: string;
}
/**
 * A person's verdict on the event, which the web application adds to its
 * metadata.json.
 */
export interface ManualReview1 {
	validated: boolean;
	source: 'web' | 'telegram';
	reviewed_at: string;
}
/**
 * names.json: the names people gave to sightings, which only the web
 * application writes; a name is shared by all its sightings.
 */
export interface NamesFile {
	version: 1;
	names: {
		[k: string]: string;
	};
	/**
	 * Those named by answering Yes to the detector's own guess, which its
	 * threshold is never set with.
	 */
	confirmed: string[];
	/**
	 * Those a person took a provider's name off.
	 */
	unnamed: string[];
	/**
	 * Those without a name that a person threw away; the detector removes them.
	 */
	discarded: string[];
}
/**
 * numbers.json: what the individuals that an outside system knows were
 * called, which only the web application writes. A number goes from one
 * animal to another, such as with the collar of one that left; a life number
 * does not. The names in the other files stay as they were given.
 */
export interface NumbersFile {
	version: 1;
	/**
	 * When that was last looked at, in the local time of the computer.
	 */
	checked: string | null;
	/**
	 * By the long number each carries for life: its names, the last one its
	 * name now.
	 */
	known: {
		[k: string]: string[];
	};
	renumbered: {
		[k: string]: Renumbered;
	};
}
/**
 * What a sighting is called since its individual got another number.
 */
export interface Renumbered {
	/**
	 * The name that names.json or provided.json has for it. With another one
	 * there, given since, this says nothing.
	 */
	was: string;
	now: string;
}
/**
 * provided.json: the names tracks had when the detector kept their
 * pictures, oldest first; a name a person gave the same sighting comes
 * before it.
 */
export interface ProvidedFile {
	version: 1;
	names: {
		[k: string]: Given;
	};
}
/**
 * The name a track was given.
 */
export interface Given {
	name: string;
	/**
	 * Who gave it: a `person`, or an outside system by its name, such as
	 * `agrigate`, or a reader by its name, such as `ear-tag`.
	 */
	by: string;
	/**
	 * Whether a person only said Yes to the detector's own guess.
	 */
	confirmed: boolean;
}
/**
 * places.json: per camera and place, how its naming goes now.
 */
export interface PlacesFile {
	version: 1;
	places: {
		[k: string]: {
			[k: string]: Tally;
		};
	};
}
/**
 * How many individuals an identity provider says a place let out while a
 * detector watched it on a camera, as far back as the provider remembers,
 * and for how many of them a track got the name.
 */
export interface Tally {
	left: number;
	named: number;
}
/**
 * seen.json: who is on each camera now, where each was last seen, and
 * which names to look at.
 */
export interface SeenFile {
	version: 1;
	/**
	 * From which likeness on a track is named by itself; None while names
	 * can only be suggested.
	 */
	threshold: number | null;
	gray: GraySeen | null;
	cameras: {
		[k: string]: CameraSeen;
	};
	last: {
		[k: string]: LastSeen;
	};
	/**
	 * First those nobody is compared with until a person looked at them.
	 */
	suspects: SuspectSighting[];
}
/**
 * The naming threshold in infrared light, once there was a track in it.
 */
export interface GraySeen {
	threshold: number | null;
}
/**
 * Who is on one camera now: those with a name, and how many have none.
 */
export interface CameraSeen {
	updated: string;
	names: string[];
	unnamed: number;
}
/**
 * Where and when someone was last seen under a name.
 */
export interface LastSeen {
	camera: string;
	seen: string;
}
/**
 * A provider-named sighting that strongly resembles another individual.
 */
export interface SuspectSighting {
	id: string;
	given: string;
	suggested: string;
}
/**
 * exits.json: per camera and place, how far finding its exit is.
 * The web application takes one out to have it found again.
 */
export interface ExitsFile {
	version: 1;
	exits: {
		[k: string]: {
			[k: string]: Finding;
		};
	};
}
/**
 * What a detector has counted to find where a place lets its individuals
 * out on a camera, and the point it found.
 */
export interface Finding {
	columns: number;
	rows: number;
	/**
	 * The point, as fractions of the picture's width and height.
	 */
	exit: [number, number] | null;
	/**
	 * Where it was found when the place last let one out.
	 */
	seen: [number, number] | null;
	/**
	 * How many times in a row it has been found about there: it counts only
	 * when found often enough.
	 */
	times: number;
	/**
	 * The last times the place let one out, oldest first, until it is found.
	 */
	let_outs: LetOut[];
}
/**
 * What a detector counted from one time a place had let an individual
 * out until the next, by cell of the picture, row after row.
 */
export interface LetOut {
	/**
	 * The cells an individual was first seen in or beside as the place let
	 * this one out.
	 */
	hits: number[];
	/**
	 * How many were first seen in or beside each cell in the times the place
	 * let one out.
	 */
	inside: {
		[k: string]: number;
	};
	/**
	 * And how many in the rest of the time.
	 */
	outside: {
		[k: string]: number;
	};
	seconds_inside: number;
	seconds_outside: number;
}
/**
 * maps.json: the floors that cameras share, by the name in that of its
 * picture.
 */
export interface MapsFile {
	version: 1;
	maps: {
		[k: string]: FloorMap;
	};
}
/**
 * A floor that some cameras see, from above.
 */
export interface FloorMap {
	cameras: {
		[k: string]: CameraView;
	};
	width: number;
	height: number;
	/**
	 * How large an individual on it is, in metres.
	 */
	size: number;
	/**
	 * How far the middles of individuals are above it, in metres.
	 */
	level: number;
	/**
	 * From how many places that two cameras showed someone at it was made.
	 */
	places: number;
}
/**
 * How a camera hangs above the floor and looks at it, as `views.py` finds
 * it, in metres and radians. A map lies in metres from its top left; a
 * picture is measured from its middle in halves of its width.
 */
export interface CameraView {
	/**
	 * In halves of the picture's width.
	 */
	focal: number;
	/**
	 * How much the lens bends lines.
	 */
	bend: number;
	/**
	 * How far it looks down.
	 */
	tilt: number;
	/**
	 * How far it hangs askew.
	 */
	roll: number;
	height: number;
	x: number;
	y: number;
	/**
	 * Which way it looks from there, clockwise from the right.
	 */
	turn: number;
}
/**
 * sighting.json: one tracked object's best pictures, saved once it has
 * been seen a while.
 */
export interface SightingFile {
	version: 1;
	id: string;
	camera: string;
	/**
	 * The class it was tracked as, such as `cow`.
	 */
	label: string;
	/**
	 * The tracker's number for it.
	 */
	track: number;
	/**
	 * When it was first seen, or when it left the place where a provider
	 * named it, in the local time of the computer it was seen on.
	 */
	seen: string;
	/**
	 * How many pictures it has: crop-1.jpg and onwards.
	 */
	crops: number;
	/**
	 * Each picture's outline as [x, y] points in its pixels, empty without a
	 * segmentation model; the model sees the pictures grey outside them.
	 */
	outlines: [number, number][][];
	/**
	 * Whether every picture is without colour, as in infrared light; None in
	 * a record of before that was kept.
	 */
	monochrome: boolean | null;
}
/**
 * reads.json: what each reader read on a track's pictures, by the
 * reader's name; replaced as more is seen.
 */
export interface ReadsFile {
	version: 1;
	readers: {
		[k: string]: ReadRecord;
	};
}
/**
 * What one reader read on a track's pictures.
 */
export interface ReadRecord {
	/**
	 * The name the reader was sure of on enough pictures, which names the
	 * track: read from read-<reader>-found.jpg.
	 */
	name: string | null;
	/**
	 * The part (x1, y1, x2, y2) of read-<reader>-picture.jpg which that is.
	 */
	box: [number, number, number, number] | null;
	/**
	 * What read-<reader>-1.jpg and onwards read as: the tallest finds, to
	 * train a reader with.
	 */
	crops: ReadCrop[];
}
export interface ReadCrop {
	read: string;
	/**
	 * How sure the reader was.
	 */
	confidence: number;
}
/**
 * From the detector: how far it is, and what goes well or wrong. What
 * people read of it is up to the application.
 */
export interface StatusRecord {
	type: 'status';
	event:
		| 'preparing'
		| 'preparation_failed'
		| 'ready'
		| 'models_ready'
		| 'frame'
		| 'inference'
		| 'processed'
		| 'offline'
		| 'notice'
		| 'backend'
		| 'validation'
		| 'validation_failed'
		| 'delivery'
		| 'delivery_failed'
		| 'waiting_delivery'
		| 'processing_resumed';
	at: string;
	camera: string | null;
	reason:
		| (
				| 'checking_hardware'
				| 'loading_hardware'
				| 'downloading_model'
				| 'converting_model'
				| 'building_engine'
				| 'opening_model'
				| 'model_refused'
				| 'model_untrusted'
				| 'model_unreachable'
				| 'model_missing'
				| 'no_directml'
				| 'no_downloaded_acceleration'
				| 'no_acceleration'
				| 'unreachable'
				| 'disconnected'
		  )
		| null;
	/**
	 * What has a name in every language: what runs a model, an HTTP status, or
	 * how large a camera's picture is.
	 */
	detail: string | null;
	detector: string | null;
	destination: string | null;
}
/**
 * From the detector: the cameras it reads itself from now on, and so can
 * give pictures of. Some cameras allow no second connection.
 */
export interface LiveCameras {
	type: 'cameras';
	cameras: string[];
}
/**
 * From the detector: the newest picture of a camera someone watches.
 */
export interface LivePicture {
	type: 'picture';
	camera: string;
	/**
	 * The JPEG file in Base64.
	 */
	jpeg: string;
}
/**
 * From the detector: what one of its detectors found in the newest
 * picture of a camera someone watches.
 */
export interface LiveFrame {
	type: 'frame';
	camera: string;
	detector: string;
	/**
	 * For how many seconds this says what is there, when nothing newer comes.
	 */
	valid_for: number;
	image: LiveImage;
	boxes: LiveBox[];
}
export interface LiveImage {
	width: number;
	height: number;
}
/**
 * Something the detector found, in pixels of the picture.
 */
export interface LiveBox {
	x1: number;
	y1: number;
	x2: number;
	y2: number;
	label: string | null;
	confidence: number | null;
	track_id: number | null;
	/**
	 * Points around it, when the model segments and it is followed.
	 */
	outline: [number, number][];
	identity: LiveIdentity | null;
}
/**
 * Who a tracked box is, once its pictures were saved as a sighting.
 */
export interface LiveIdentity {
	/**
	 * The kind of individual it is, by its ID in the settings.
	 */
	kind: string;
	sighting: string;
	/**
	 * Set when it is recognised, or was given a name: by a person, an
	 * identity provider or a reader of the name it carries.
	 */
	name: string | null;
	/**
	 * The named individuals it resembles most, best first.
	 */
	candidates: LiveCandidate[];
}
export interface LiveCandidate {
	name: string;
	score: number;
}
/**
 * To the detector: finish what was seen, deliver it, and stop.
 */
export interface Stop {
	type: 'stop';
}
/**
 * To the detector: what someone looks at from now on, and nothing else.
 */
export interface Watch {
	type: 'watch';
	/**
	 * The cameras whose pictures are shown.
	 */
	pictures: string[];
	/**
	 * The cameras of which is shown what was found.
	 */
	frames: string[];
}
/**
 * To the detector: what happened at the places of an outside system,
 * oldest first, also what did before the detector started.
 */
export interface Happened {
	type: 'happened';
	provider: 'agrigate';
	/**
	 * The kind of individual the names are for.
	 */
	kind: string;
	events: PlaceEvent[];
}
/**
 * What happened at a place where another system knows who is there, such
 * as a milking robot. Whom it refused leaves it at once.
 */
export interface PlaceEvent {
	at: string;
	/**
	 * Its name, as the `exits` of a camera have it.
	 */
	place: string;
	what: 'identified' | 'visit_started' | 'visit_ended' | 'refused';
	/**
	 * The name the system has for it; None when it did not say.
	 */
	individual: string | null;
}
/**
 * To the detector: every individual of a kind that an outside system
 * knows, instead of those it knew before. From then on a name that a reader
 * reads counts only when one of them carries it.
 */
export interface Known {
	type: 'known';
	provider: 'agrigate';
	kind: string;
	individuals: KnownIndividual[];
}
export interface KnownIndividual {
	name: string;
	/**
	 * Numbers it carries on itself, as they are read.
	 */
	numbers: string[];
	/**
	 * Numbers it carries of which only the end is large enough to read.
	 */
	long_numbers: string[];
	/**
	 * What messages can tell of it, by the ID that the `facts` of a detector
	 * have, in the language of the application.
	 */
	facts: {
		[k: string]: string;
	};
}
/**
 * To the detector: how its messages to people say something, in the
 * language of the application.
 */
export interface Words {
	type: 'words';
	question: string;
	/**
	 * What an individual of a kind is called in full, with its name or number
	 * in the place of `{name}`.
	 */
	individuals: {
		[k: string]: string;
	};
}
