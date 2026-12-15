import { ConfigurationError } from '../../configuration.ts';
import type { Configuration, IndividualsConfig } from '../../schema.ts';

type Readers = NonNullable<NonNullable<IndividualsConfig['providers']>['readers']>;

/**
 * What an installation chooses of its readers, as it connects Agrigate: the cameras each reads on
 * and whether it reads the herd's numbers. A preset gives the rest, so these are left out of what
 * names its version and kept when it gets newer settings.
 */
export const OWN_READER_SETTINGS = ['cameras', 'herd'] as const;

/** The readers without what the installation chose of them. */
export function presetReaders(readers: Readers | undefined): Readers | undefined {
	if (!readers) return readers;
	return Object.fromEntries(
		Object.entries(readers).map(([name, reader]) => {
			const rest = { ...reader };
			for (const key of OWN_READER_SETTINGS) delete rest[key];
			return [name, rest];
		})
	);
}

/**
 * The readers read the herd's numbers whenever Agrigate is connected, so a read and a place give a
 * cow one name, and the tag's number itself without it. A reader keeps the cameras chosen for one
 * of its name before.
 */
export function fitReaders(individuals: IndividualsConfig, before?: Readers): void {
	const providers = individuals.providers;
	if (!providers?.readers) return;
	const herd = Boolean(providers.agrigate);
	providers.readers = Object.fromEntries(
		Object.entries(providers.readers).map(([name, reader]) => {
			const cameras = before?.[name]?.cameras ?? reader.cameras;
			const fitted = { ...reader };
			if (herd) fitted.herd = true;
			else delete fitted.herd;
			if (cameras) fitted.cameras = cameras;
			else delete fitted.cameras;
			return [name, fitted];
		})
	);
}

/**
 * Read on these camera addresses. They are the cameras the individuals are followed on; reading on
 * all of them is the default, so that choice is saved without a list.
 */
export function chooseReaderCameras(document: Configuration, sources: string[]): void {
	const readers = document.config.individuals?.providers?.readers;
	if (!readers || !Object.keys(readers).length)
		throw new ConfigurationError('This identity preset reads no tags.');
	const followed = followedSources(document);
	if (sources.some((source) => !followed.includes(source)))
		throw new ConfigurationError('This camera no longer exists.');
	for (const reader of Object.values(readers)) {
		if (followed.every((source) => sources.includes(source))) delete reader.cameras;
		else reader.cameras = followed.filter((source) => sources.includes(source));
	}
}

/** The camera addresses a detector that follows and outlines individuals watches. */
export function followedSources({ config }: Configuration): string[] {
	return [
		...new Set(
			config.detectors
				.filter((rule) => rule.yolo?.tracking && rule.yolo.task === 'segment')
				.flatMap((rule) => rule.detection.source)
		)
	];
}

/** A reader reads on a camera at its new address, and no longer on one that is gone. */
export function moveReaderCamera(document: Configuration, from: string, to: string | null): void {
	for (const reader of Object.values(document.config.individuals?.providers?.readers ?? {})) {
		if (!reader.cameras?.includes(from)) continue;
		reader.cameras = to
			? reader.cameras.map((source) => (source === from ? to : source))
			: reader.cameras.filter((source) => source !== from);
	}
}
