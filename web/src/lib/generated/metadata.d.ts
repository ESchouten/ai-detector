/** Generated from config/metadata.schema.json. Run pnpm schema:generate; do not edit. */

export type Timestamp = string;
export type EventId = string | null;
export type Camera = string | null;
export type Validated = boolean | null;
export type Confidence = number;
export type Detections = number;
export type Start = string;
export type End = string;
export type Duration = number;
export type X1 = number;
export type Y1 = number;
export type X2 = number;
export type Y2 = number;
export type ValidationError = string | null;
export type Decision = 'likely_false' | 'likely_real' | 'uncertain' | 'learning' | 'unavailable';
export type Filtered = boolean;
export type Source = ('model' | 'reviews') | null;
export type Label = string | null;
export type Positives = number;
export type Negatives = number;
export type Frames = number;
export type PositiveSimilarity = number | null;
export type NegativeSimilarity = number | null;
export type ModelKey = string | null;
export type Mode = 'observe' | 'filter';
export type ExamplesMin = number;
export type SimilarityMin = number;
export type MarginMin = number;
export type OffsetSeconds = number;
export type Label1 = string;
export type PositiveSimilarity1 = number | null;
export type NegativeSimilarity1 = number | null;
export type Samples = DinoSample[];
export type Individuals = IndividualMetadata[] | null;
export type Track = number;
export type Label2 = string;
export type Sighting = string;
export type Name = string | null;
export type Name1 = string;
export type Score = number;
export type Candidates = CandidateMetadata[];
export type IndividualsError = string | null;
export type Validated1 = boolean;
export type Source1 = 'web' | 'telegram';
export type ReviewedAt = string;

export interface EventMetadata {
	timestamp: Timestamp;
	event_id?: EventId;
	camera?: Camera;
	validated: Validated;
	confidence: Confidence;
	confidences: Confidences;
	detections: Detections;
	start: Start;
	end: End;
	duration: Duration;
	crop?: CropMetadata | null;
	validation_error?: ValidationError;
	dino?: DinoReview | null;
	individuals?: Individuals;
	individuals_error?: IndividualsError;
	review?: ManualReview | null;
}
export interface Confidences {
	[k: string]: number;
}
export interface CropMetadata {
	x1: X1;
	y1: Y1;
	x2: X2;
	y2: Y2;
	[k: string]: unknown;
}
/**
 * Independent advice, kept even when it did not decide delivery.
 *
 * `source` says what the decision rests on: the camera's reviewed
 * recordings, or else the model's own class scores.
 */
export interface DinoReview {
	decision: Decision;
	filtered?: Filtered;
	source?: Source;
	label?: Label;
	positives?: Positives;
	negatives?: Negatives;
	frames?: Frames;
	positive_similarity?: PositiveSimilarity;
	negative_similarity?: NegativeSimilarity;
	rule?: DinoRule | null;
	samples?: Samples;
}
/**
 * Identify the model and thresholds used when the event occurred.
 *
 * `confidence` holds, per class the model judges for this detector, the
 * score from which a box counts as real. It is empty for a model that only
 * gives embeddings.
 */
export interface DinoRule {
	model_key: ModelKey;
	mode: Mode;
	confidence: Confidence1;
	examples_min: ExamplesMin;
	similarity_min: SimilarityMin;
	margin_min: MarginMin;
}
export interface Confidence1 {
	[k: string]: number;
}
/**
 * One box of a sampled observation, timed from the start of the event.
 *
 * `scores` are the model's for the classes it judges, empty when it cannot
 * judge a box of this label. The similarities are to the camera's reviewed
 * recordings, absent when they were not compared.
 */
export interface DinoSample {
	offset_seconds: OffsetSeconds;
	label: Label1;
	scores?: Scores;
	positive_similarity?: PositiveSimilarity1;
	negative_similarity?: NegativeSimilarity1;
}
export interface Scores {
	[k: string]: number;
}
/**
 * A tracked object of the event and the named individuals it resembles most.
 */
export interface IndividualMetadata {
	track: Track;
	label: Label2;
	sighting: Sighting;
	name: Name;
	candidates: Candidates;
}
export interface CandidateMetadata {
	name: Name1;
	score: Score;
}
/**
 * A person's verdict on the event, from the web application or Telegram.
 */
export interface ManualReview {
	validated: Validated1;
	source: Source1;
	reviewed_at: ReviewedAt;
}
