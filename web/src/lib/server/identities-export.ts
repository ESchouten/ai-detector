import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { version } from '../version.ts';
import type { IndividualsFolders, NamedSighting } from './individuals-folder.ts';
import { isMissingFile } from './json-file.ts';
import { zipDownload, type ZipEntry } from './zip-download.ts';

/** The pictures of the named sightings and a manifest.json describing each picture and its name. */
async function* identityFiles(
	individuals: IndividualsFolders,
	named: NamedSighting[]
): AsyncGenerator<ZipEntry> {
	const photos = [];
	for (const sighting of named) {
		const folder = individuals.of(sighting.kind);
		for (let crop = 1; crop <= sighting.crops; crop++) {
			const file = folder.picture(sighting.id, `crop-${crop}.jpg`)!;
			let sha256: string;
			try {
				sha256 = createHash('sha256')
					.update(await readFile(file))
					.digest('hex');
			} catch (error) {
				// The detector removed the sighting meanwhile.
				if (isMissingFile(error)) continue;
				throw error;
			}
			const name = `photos/${sighting.id}/crop-${crop}.jpg`;
			photos.push({
				key: `${sighting.id}-${crop}`,
				individual: sighting.name,
				kind: sighting.kind,
				label: sighting.label,
				t: new Date(sighting.seen).getTime() / 1000,
				camera: sighting.camera,
				track: sighting.track,
				source: sighting.source,
				confirmed: sighting.confirmed,
				monochrome: sighting.monochrome,
				visit: sighting.id,
				file: name,
				sha256,
				outline: sighting.outlines[crop - 1] ?? []
			});
			yield { name, file };
		}
	}
	const manifest = {
		app: 'AI Detector',
		version,
		created: new Date().toISOString(),
		photo_key: "sighting id + '-' + picture; sha256 = hash of the jpg",
		label:
			'the class the individual was tracked as; individual is its name, which means one of its kind',
		source:
			'who gave the name: person, a reader by its name, such as ear-tag, or an identity provider, such as agrigate',
		track:
			'per-camera tracker ID (resets after a detector restart); group by (camera, track, date), and split by day for evaluation',
		confirmed: "true when a person answered Yes to the detector's own guess",
		monochrome:
			'true when every saved crop was monochrome (e.g. night infrared), or null if unrecorded',
		outline: 'the individual in the picture, as x, y points in its pixels',
		photos,
		individuals: [...new Set(photos.map((photo) => photo.individual))].sort()
	};
	yield { name: 'manifest.json', content: JSON.stringify(manifest, null, 1) };
}

export async function exportIdentities(
	individuals: IndividualsFolders,
	request: Request
): Promise<Response> {
	const kinds = await Promise.all((await individuals.all()).map((folder) => folder.named()));
	const named = kinds.flat();
	if (!named.length) return new Response('No identities named yet.', { status: 404 });
	return zipDownload(
		`AI-Detector-identities-${new Date().toISOString().slice(0, 10)}.zip`,
		identityFiles(individuals, named),
		request
	);
}
