import { ConfigurationError, followedCameras } from '../../configuration.ts';
import type { Config } from '../../schema.ts';

const readerNames = ({ individuals }: Config) => Object.keys(individuals?.readers ?? {});

/** The followed cameras that every reader reads, by ID, or null without a reader. */
export function readerCameras(config: Config): string[] | null {
	const names = readerNames(config);
	if (!names.length) return null;
	return [...followedCameras(config)].filter((id) =>
		names.every((name) => config.cameras[id].readers?.includes(name))
	);
}

/**
 * Every reader reads these cameras, of those the individuals are followed on, and no other: none
 * turns reading off, and a camera added later is not read until it is chosen.
 */
export function chooseReaderCameras(config: Config, chosen: string[]): void {
	const readers = readerNames(config);
	if (!readers.length) throw new ConfigurationError('This identity preset has no reader.');
	const followed = followedCameras(config);
	for (const [id, camera] of Object.entries(config.cameras)) {
		if (chosen.includes(id) && followed.has(id)) camera.readers = readers;
		else delete camera.readers;
	}
}
