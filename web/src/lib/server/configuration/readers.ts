import { ConfigurationError } from '../../configuration.ts';
import type { Configuration, IndividualsConfig } from '../../schema.ts';

type Readers = NonNullable<NonNullable<IndividualsConfig['providers']>['readers']>;

/** Readers as a version saved them that this one may not read. */
export type SavedReaders = Record<string, { cameras?: string[] | null } | undefined>;

/**
 * The readers without the cameras they read, which are the installation's own as a detector's
 * cameras are: a preset gives the rest.
 */
export function withoutCameras(readers: Readers | undefined): Readers | undefined {
	return (
		readers &&
		Object.fromEntries(
			Object.entries(readers).map(([name, reader]) => [name, { ...reader, cameras: undefined }])
		)
	);
}

/** A preset's readers, each reading the cameras chosen before for the reader of its name. */
export function keepCameras(individuals: IndividualsConfig, before?: SavedReaders): void {
	const providers = individuals.providers;
	if (!providers?.readers) return;
	providers.readers = Object.fromEntries(
		Object.entries(providers.readers).map(([name, reader]) => {
			const cameras = before?.[name]?.cameras;
			return [name, cameras ? { ...reader, cameras } : reader];
		})
	);
}

/** The camera addresses a detector that follows and outlines individuals watches. */
function followed({ config }: Configuration): string[] {
	return config.detectors
		.filter((rule) => rule.yolo?.tracking && rule.yolo.task === 'segment')
		.flatMap((rule) => rule.detection.source);
}

/** The addresses of the followed cameras that every reader reads, or null without a reader. */
export function readerCameras(document: Configuration): string[] | null {
	const readers = Object.values(document.config.individuals?.providers?.readers ?? {});
	if (!readers.length) return null;
	return followed(document).filter((source) =>
		readers.every(({ cameras }) => !cameras || cameras.includes(source))
	);
}

/**
 * Every reader reads these camera addresses, of those the individuals are followed on, and no
 * other: none turns reading off, and a camera added later is not read until it is chosen.
 */
export function chooseReaderCameras(document: Configuration, sources: string[]): void {
	const readers = Object.values(document.config.individuals?.providers?.readers ?? {});
	if (!readers.length) throw new ConfigurationError('This identity preset has no reader.');
	const cameras = followed(document).filter((source) => sources.includes(source));
	for (const reader of readers) reader.cameras = [...new Set(cameras)];
}

/** A reader reads a camera at its new address, and no longer one that is gone. */
export function moveReaderCamera(document: Configuration, from: string, to: string | null): void {
	for (const reader of Object.values(document.config.individuals?.providers?.readers ?? {})) {
		if (!reader.cameras?.includes(from)) continue;
		reader.cameras = to
			? reader.cameras.map((source) => (source === from ? to : source))
			: reader.cameras.filter((source) => source !== from);
	}
}
