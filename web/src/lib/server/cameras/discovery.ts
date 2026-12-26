import { connect } from 'node:net';
import os from 'node:os';
import { Discovery, isSenderNotAuthorizedFault, Onvif, OnvifAuthError, OnvifError } from 'onvif';
import * as v from 'valibot';
import { PRIVATE_IP } from '../../../../desktop/network-addresses.ts';
import type { CameraConnectionInput, CameraProfile, DiscoveredCamera } from '../../cameras.ts';
import type { Camera } from '../../schema.ts';
import { UserError } from '../../user-error.ts';
import { cameraAddress, cameraStream, connectionFailure } from './connection.ts';
import { webLog } from '../web-log.ts';

const probeReply = v.object({
	probeMatches: v.object({
		probeMatch: v.object({
			XAddrs: v.string(),
			scopes: v.optional(v.union([v.string(), v.object({ _: v.string() })]), '')
		})
	})
});
// The SDK turns a token or name of digits into a number.
const text = v.pipe(v.union([v.string(), v.number()]), v.transform(String));
const mediaProfile = v.object({ token: text, name: v.optional(text) });

function cameraName(scopes: string, fallback: string): string {
	const prefix = 'onvif://www.onvif.org/name/';
	const name = scopes.split(/\s+/).find((scope) => scope.startsWith(prefix));
	if (!name) return fallback;
	try {
		return decodeURIComponent(name.slice(prefix.length)) || fallback;
	} catch {
		return fallback;
	}
}

export function discoveredCameras(replies: unknown[]): DiscoveredCamera[] {
	const cameras = new Map<string, DiscoveredCamera>();
	for (const reply of replies) {
		const parsed = v.safeParse(probeReply, reply);
		if (!parsed.success) continue;
		const match = parsed.output.probeMatches.probeMatch;
		for (const value of match.XAddrs.split(/\s+/)) {
			try {
				const address = cameraAddress(value);
				address.search = '';
				address.hash = '';
				const scopes = typeof match.scopes === 'string' ? match.scopes : match.scopes._;
				const name = cameraName(scopes, address.hostname);
				cameras.set(address.href, { address: address.href, name });
				break;
			} catch (cause) {
				// Discovery replies are external input; one malformed address must not hide other devices.
				if (!(cause instanceof UserError)) throw cause;
			}
		}
	}
	return [...cameras.values()].sort((a, b) => a.name.localeCompare(b.name));
}

type CameraDiscovery = { cameras: DiscoveredCamera[]; message?: string };
let pendingDiscovery: Promise<CameraDiscovery> | undefined;

export function discoverCameras(): Promise<CameraDiscovery> {
	pendingDiscovery ??= scanCameras().finally(() => {
		pendingDiscovery = undefined;
	});
	return pendingDiscovery;
}

/** This computer's addresses on its networks, by connection. */
export function localAddresses(): { connection: string; address: string }[] {
	return Object.entries(os.networkInterfaces()).flatMap(([connection, addresses]) =>
		(addresses ?? [])
			.filter(({ family, internal }) => family === /* @wc-ignore */ 'IPv4' && !internal)
			.map(({ address }) => ({ connection, address }))
	);
}

/** The ports cameras and recorders serve ONVIF on: the standard one, then Reolink's and other makers' own. */
const ONVIF_PORTS = [80, 8000, 8080, 2020, 8899];
const DATE_REQUEST =
	'<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"><s:Body><GetSystemDateAndTime xmlns="http://www.onvif.org/ver10/device/wsdl"/></s:Body></s:Envelope>';

export function open(host: string, port: number): Promise<boolean> {
	return new Promise((resolve) => {
		const socket = connect({ host, port, timeout: 500 });
		const done = (result: boolean) => {
			socket.destroy();
			resolve(result);
		};
		socket.once('connect', () => done(true));
		socket.once('timeout', () => done(false));
		socket.once('error', () => done(false));
	});
}

/** Whether an address answers the one ONVIF question that needs no login. */
async function speaksOnvif(address: string): Promise<boolean> {
	try {
		const response = await fetch(address, {
			method: 'POST',
			headers: { 'Content-Type': 'application/soap+xml; charset=utf-8' },
			body: DATE_REQUEST,
			signal: AbortSignal.timeout(2000)
		});
		return (await response.text()).includes('GetSystemDateAndTimeResponse');
	} catch {
		return false;
	}
}

/**
 * The cameras among some addresses, found by asking each one directly. Announcements do not
 * get through on every network: a firewall may drop them, and some cameras never answer the
 * call, while they do answer when spoken to.
 */
export async function camerasAt(hosts: string[], ports = ONVIF_PORTS): Promise<DiscoveredCamera[]> {
	const found = await Promise.all(
		// Two connections can be on one network, such as a cable and Wi-Fi.
		[...new Set(hosts)].map(async (host) => {
			for (const port of ports) {
				const address = `http://${host}${port === 80 ? '' : `:${port}`}/onvif/device_service`;
				if ((await open(host, port)) && (await speaksOnvif(address)))
					return { address, name: host };
			}
		})
	);
	return found.filter((camera) => camera !== undefined);
}

/** The other addresses of a home or farm network this computer is on. */
export function neighbours(address: string): string[] {
	if (!PRIVATE_IP.test(address)) return [];
	const network = address.slice(0, address.lastIndexOf('.'));
	return Array.from({ length: 254 }, (_, index) => `${network}.${index + 1}`).filter(
		(host) => host !== address
	);
}

async function scanCameras(): Promise<CameraDiscovery> {
	let incomplete = false;
	const onError = () => {
		incomplete = true;
	};
	Discovery.on('error', onError);
	try {
		const local = localAddresses();
		const [announced, asked] = await Promise.all([
			// A computer often has several connections; every camera on each announces itself.
			Promise.all(
				local.map(({ connection }) =>
					Discovery.probe({
						device: connection,
						type: 'udp4',
						types: ['dn:NetworkVideoTransmitter'],
						resolve: false,
						timeout: 5000
					})
				)
			),
			camerasAt(local.flatMap(({ address }) => neighbours(address)))
		]);
		const cameras = discoveredCameras(announced.flat());
		const known = new Set(cameras.map(({ address }) => new URL(address).hostname));
		cameras.push(...asked.filter(({ address }) => !known.has(new URL(address).hostname)));
		webLog.info(
			`Camera search on ${local.length} connection(s): ${announced.flat().length} announced, ${asked.length} answered when asked, ${cameras.length} listed`
		);
		return {
			cameras,
			message: incomplete
				? 'Camera search was incomplete. Check local network access, or enter a stream URL manually.'
				: cameras.length === 0
					? 'No cameras found. Check that this computer and camera use the same network and allow local network access, or enter its stream URL manually.'
					: undefined
		};
	} finally {
		Discovery.off('error', onError);
	}
}

/** The ONVIF device at an address. Closing it is up to the caller. */
export function onvifCamera(address: URL, username: string, password: string): Onvif {
	const url = new URL(address);
	if (url.pathname === '/') url.pathname = '/onvif/device_service';
	// A recorder with many channels can take well over ten seconds to list them.
	return new Onvif({ url, username, password, timeout: 20000 });
}

/** The device's clock, which every login is timed by. Some tell it only to who is logged in already. */
export async function readClock(camera: Onvif): Promise<void> {
	await camera.getSystemDateAndTime().catch((cause) => {
		if (!(cause instanceof OnvifAuthError)) throw cause;
	});
}

/** Where the device answers which question; older ones list capabilities instead of services. */
export async function findServices(camera: Onvif): Promise<void> {
	await camera.device.getServices().catch(() => camera.device.getCapabilities());
}

export async function resolveCameraStream(
	input: CameraConnectionInput
): Promise<{ source: string; profiles: CameraProfile[]; onvif?: Camera['onvif'] }> {
	if (input.streamUri)
		return { source: cameraStream(input.streamUri, input.username, input.password), profiles: [] };
	const address = cameraAddress(input.address);
	const camera = onvifCamera(address, input.username, input.password);
	try {
		await readClock(camera);
		await findServices(camera);
		const profiles = (await camera.media.getProfiles()).flatMap((profile) => {
			const parsed = v.safeParse(mediaProfile, profile);
			if (!parsed.success) return [];
			const { token, name } = parsed.output;
			return [{ token, name: name ?? `Camera ${token}` }];
		});
		if (!profiles.length)
			throw new UserError(
				'This device did not provide a video stream. Check that camera streaming is enabled or enter its stream URL manually.'
			);
		const selected = input.profileToken ?? profiles[0].token;
		if (!profiles.some((profile) => profile.token === selected))
			throw new UserError(
				'That camera channel is no longer available. Connect again and choose a channel.'
			);
		const stream = await camera.media.getStreamUri({ protocol: 'RTSP', profileToken: selected });
		if (!stream?.uri) throw new UserError('The camera did not return a stream address.');
		return {
			source: cameraStream(stream.uri, input.username, input.password),
			profiles,
			onvif: { address: `${address.origin}${address.pathname}`, profile: selected }
		};
	} catch (cause) {
		if (cause instanceof UserError) throw cause;
		const status = cause instanceof OnvifError ? cause.statusCode : undefined;
		// The person is told what to do; the log keeps what the camera or the SDK said.
		webLog.warn(
			`Camera at ${address.host} did not connect (${status ? `HTTP ${status}` : 'no answer'}): ${(cause as Error).message}`,
			cause
		);
		if (isSenderNotAuthorizedFault(cause)) throw connectionFailure('HTTP 401');
		throw connectionFailure(status ? `HTTP ${status}` : cause);
	} finally {
		await camera.close();
	}
}
