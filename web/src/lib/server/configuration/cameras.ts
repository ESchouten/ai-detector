import { createHash } from 'node:crypto';
import type * as v from 'valibot';
import { ConfigurationError, type cameraInput } from '../../configuration.ts';
import type { Camera, CameraDevice, Config } from '../../schema.ts';
import { movedSource } from '../cameras/connection.ts';
import type { CameraMove } from '../cameras/identity.ts';
import { identityDetector, turnOffIdentity } from './followed-presets.ts';

/**
 * The ID for a camera added at this address, which it keeps when its address changes. It is what
 * recordings called a camera before cameras had an ID, unless one that moved away has it.
 */
export function cameraId(source: string, taken: object = {}): string {
	for (let attempt = 0; ; attempt++) {
		const name = attempt ? `${source}#${attempt}` : source;
		const id = createHash('sha256').update(name).digest('hex').slice(0, 12);
		if (!Object.hasOwn(taken, id)) return id;
	}
}

export function savedCamera({ cameras }: Config, id: string): Camera {
	if (!Object.hasOwn(cameras, id)) throw new ConfigurationError('This camera no longer exists.');
	return cameras[id];
}

export function saveCamera(
	config: Config,
	{ id, name, source, onvif }: v.InferOutput<typeof cameraInput>
): string {
	const previous = id === undefined ? undefined : savedCamera(config, id);
	const others = Object.values(config.cameras).filter((camera) => camera !== previous);
	if (others.some((camera) => camera.source === source))
		throw new ConfigurationError('This camera is already saved. Edit it from Cameras.');
	if (others.some((camera) => camera.name === name))
		throw new ConfigurationError('A camera with this name already exists. Choose another name.');
	const camera: Camera = { ...previous, name, source };
	// Another address can be another camera, so nothing found out at the old one still holds.
	if (previous?.source !== source) {
		delete camera.device;
		delete camera.onvif;
	}
	if (onvif) camera.onvif = onvif;
	else if (onvif === null) delete camera.onvif;
	id ??= cameraId(source, config.cameras);
	config.cameras[id] = camera;
	return id;
}

/** Removes a camera, with the detectors that watched no other. */
export function removeCamera(config: Config, id: string): void {
	savedCamera(config, id);
	delete config.cameras[id];
	const following = identityDetector(config);
	for (const [name, { cameras }] of Object.entries(config.detectors)) {
		delete cameras[id];
		if (Object.keys(cameras).length) continue;
		if (name === following) turnOffIdentity(config);
		else delete config.detectors[name];
	}
}

/** Notes what tells a camera apart, unless its address was changed meanwhile. */
export function rememberCameraDevice(
	{ cameras }: Config,
	id: string,
	source: string,
	device: CameraDevice
): void {
	if (cameras[id]?.source === source) cameras[id].device = device;
}

/**
 * Follows cameras to the addresses they were found at. Gives back the moves made: not those of a
 * camera that was changed or removed meanwhile, or that would take the address of another saved
 * camera.
 */
export function relocateCameras({ cameras }: Config, moves: CameraMove[]): CameraMove[] {
	return moves.filter(({ id, source, host }) => {
		const camera = cameras[id];
		const moved = movedSource(source, host);
		if (camera?.source !== source) return false;
		if (Object.values(cameras).some((other) => other.source === moved)) return false;
		camera.source = moved;
		if (camera.onvif) camera.onvif.address = movedSource(camera.onvif.address, host);
		return true;
	});
}
