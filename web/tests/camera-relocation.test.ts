import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { RuntimeStatus } from '../src/lib/runtime.ts';
import type { Config } from '../src/lib/schema.ts';
import { movedSource } from '../src/lib/server/cameras/connection.ts';
import {
	macAddress,
	neighbourTable,
	onvifIdentity,
	type CameraMove
} from '../src/lib/server/cameras/identity.ts';
import { CameraRelocation, relocationNotice } from '../src/lib/server/cameras/relocation.ts';
import {
	addMonitoredCamera,
	fakeRuntime,
	settings,
	settingsStore
} from './support/configuration.ts';
import { server } from './support/http.ts';

test('neighbour tables of Linux, macOS and Windows give each address its MAC address', () => {
	const linux = [
		'IP address       HW type     Flags       HW address            Mask     Device',
		'192.168.1.23     0x1         0x2         a4:14:37:0b:2c:9e     *        eth0',
		'192.168.1.40     0x1         0x0         00:00:00:00:00:00     *        eth0'
	].join('\n');
	const macos = [
		'? (192.168.1.23) at a4:14:37:b:2c:9e on en0 ifscope [ethernet]',
		'? (192.168.1.255) at ff:ff:ff:ff:ff:ff on en0 ifscope [ethernet]',
		'? (192.168.1.41) at (incomplete) on en0 ifscope [ethernet]'
	].join('\n');
	const windows = [
		'Interface: 192.168.1.5 --- 0xb',
		'  Internet Address      Physical Address      Type',
		'  192.168.1.23          a4-14-37-0b-2c-9e     dynamic',
		'  224.0.0.22            01-00-5e-00-00-16     static'
	].join('\r\n');
	const camera = ['192.168.1.23', 'a4:14:37:0b:2c:9e'];
	assert.deepEqual([...neighbourTable(linux)], [camera]);
	assert.deepEqual([...neighbourTable(macos)], [camera]);
	assert.deepEqual([...neighbourTable(windows)], [camera, ['224.0.0.22', '01:00:5e:00:00:16']]);
	assert.equal(macAddress('A4-14-37-0B-2C-9E'), 'a4:14:37:0b:2c:9e');
	assert.equal(macAddress('not a mac'), undefined);
});

test('a moved camera keeps its port, path and login', () => {
	assert.equal(
		movedSource('rtsp://farm:p%40ss@192.168.1.23:554/Streaming/101', '192.168.1.41'),
		'rtsp://farm:p%40ss@192.168.1.41:554/Streaming/101'
	);
	assert.equal(
		movedSource('http://192.168.1.23:8000/onvif/device_service', '192.168.1.41'),
		'http://192.168.1.41:8000/onvif/device_service'
	);
});

test('ONVIF identity keeps the serial number exactly as the camera writes it', async (t) => {
	const address = await server(t, async (req, res) => {
		const chunks = [];
		for await (const chunk of req) chunks.push(chunk);
		const body = Buffer.concat(chunks).toString();
		const replies: Record<string, string> = {
			GetSystemDateAndTime:
				'<tds:GetSystemDateAndTimeResponse><tds:SystemDateAndTime><tt:DateTimeType>NTP</tt:DateTimeType></tds:SystemDateAndTime></tds:GetSystemDateAndTimeResponse>',
			GetServices: `<tds:GetServicesResponse><tds:Service><tds:Namespace>http://www.onvif.org/ver10/media/wsdl</tds:Namespace><tds:XAddr>${address}/media</tds:XAddr></tds:Service><tds:Service><tds:Namespace>http://www.onvif.org/ver10/device/wsdl</tds:Namespace><tds:XAddr>${address}/onvif/device_service</tds:XAddr></tds:Service></tds:GetServicesResponse>`,
			GetDeviceInformation:
				'<tds:GetDeviceInformationResponse><tds:Manufacturer>Cam</tds:Manufacturer><tds:SerialNumber>00012345678901234567</tds:SerialNumber></tds:GetDeviceInformationResponse>',
			GetNetworkInterfaces:
				'<tds:GetNetworkInterfacesResponse><tds:NetworkInterfaces token="eth0"><tt:Info><tt:HwAddress>A4-14-37-0B-2C-9E</tt:HwAddress></tt:Info></tds:NetworkInterfaces></tds:GetNetworkInterfacesResponse>'
		};
		const operation = Object.keys(replies).find((name) => body.includes(`<${name}`));
		res.writeHead(operation ? 200 : 400, { 'Content-Type': 'application/soap+xml' });
		res.end(
			`<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" xmlns:tds="http://www.onvif.org/ver10/device/wsdl" xmlns:tt="http://www.onvif.org/ver10/schema"><s:Body>${operation ? replies[operation] : '<s:Fault/>'}</s:Body></s:Envelope>`
		);
	});
	assert.deepEqual(await onvifIdentity(`${address}/onvif/device_service`, 'farm', 'secret'), {
		serial: '00012345678901234567',
		mac: 'a4:14:37:0b:2c:9e'
	});
	assert.deepEqual(await onvifIdentity('http://127.0.0.1:9/onvif/device_service', '', ''), {});
});

test('a camera that moved keeps everything but its address, and detection goes on there', async (t) => {
	const { calls, runtime } = fakeRuntime();
	const { store } = await settingsStore(t, runtime);
	const source = 'rtsp://farm:secret@192.168.1.23/live';
	const onvif = { address: 'http://192.168.1.23/onvif/device_service', profile: 'main' };
	const pen = { name: 'Pen', source, onvif };
	const { camera: id } = await addMonitoredCamera(store, pen, 'cow-catcher');
	const other = await store.saveCamera({ name: 'Other', source: 'rtsp://192.168.1.43/live' });
	const device = { mac: 'a4:14:37:0b:2c:9e' };
	await store.rememberCameraDevice(id, source, device);
	const before = await store.read();
	calls.length = 0;

	const moves = await store.relocateCameras([
		{ id, source, host: '192.168.1.41' },
		{ id: 'removed', source: 'rtsp://192.168.1.50/live', host: '192.168.1.51' }
	]);
	assert.deepEqual(moves, [{ id, source, host: '192.168.1.41' }]);
	const moved = 'rtsp://farm:secret@192.168.1.41/live';
	assert.deepEqual(await store.read(), {
		...before,
		cameras: {
			...before.cameras,
			[id]: {
				name: 'Pen',
				source: moved,
				onvif: { address: 'http://192.168.1.41/onvif/device_service', profile: 'main' },
				device
			}
		}
	});
	assert.deepEqual(calls, ['validate', 'apply']);

	// A camera someone changed meanwhile stays as they left it, and no two get one address.
	assert.deepEqual(await store.relocateCameras([{ id, source, host: '192.168.1.42' }]), []);
	await store.saveCamera({ id, name: 'Pen', source: 'rtsp://192.168.1.41/live' });
	const taken = { id: other, source: 'rtsp://192.168.1.43/live', host: '192.168.1.41' };
	assert.deepEqual(await store.relocateCameras([taken]), []);
});

const alarm = { topic: 'aidetector-farm', outages: true };
const watched = (changes: Partial<Config> = {}): Config => ({
	...settings({
		alarm,
		cameras: {
			pen: { name: 'Pen', source: 'rtsp://192.168.1.23/live', device: { mac: 'a4:14:37:0b:2c:9e' } }
		},
		detectors: { cows: { cameras: { pen: {} }, exporters: { alarm: true } } }
	}),
	...changes
});

function relocation(config: Config, state: 'offline' | 'failed' | 'monitoring') {
	const sent: string[] = [];
	const located: string[][] = [];
	const learned: string[] = [];
	const status = () =>
		({
			cameras: Object.keys(config.cameras).map((id) => ({ id, state }))
		}) as unknown as RuntimeStatus;
	const watch = new CameraRelocation({
		monitored: { monitoring: true, status },
		settings: async () => config,
		remember: async () => undefined,
		relocate: async (moves: CameraMove[]) => moves,
		send: async (_topic, text) => void sent.push(text),
		log: () => undefined,
		warn: (message, error) => assert.fail(`${message}: ${error}`),
		learn: async ({ id }) => {
			learned.push(id);
			return undefined;
		},
		locate: async (lost) => {
			located.push(lost.map(({ id }) => id));
			return lost.map(({ id, source }) => ({ id, source, host: '192.168.1.41' }));
		}
	});
	return { watch, sent, located, learned };
}

test('a camera without pictures for two minutes is looked for, at most every five minutes', async () => {
	const { watch, sent, located, learned } = relocation(watched(), 'offline');
	await watch.sample(0);
	await watch.sample(119000);
	assert.deepEqual(located, []);
	await watch.sample(120000);
	assert.deepEqual(located, [['pen']]);
	assert.equal(sent.length, 1);
	assert.match(sent[0], /Pen got a new network address \(192\.168\.1\.41\)/);
	assert.match(sent[0], /DHCP reservation/);
	await watch.sample(300000);
	assert.equal(located.length, 1);
	assert.deepEqual(learned, []);
});

test('a watched camera is asked once what tells it apart; a lost one without that is not searched', async () => {
	const unknown = watched({ cameras: { pen: { name: 'Pen', source: 'rtsp://x/live' } } });
	const seen = relocation(unknown, 'monitoring');
	await seen.watch.sample(0);
	await seen.watch.sample(10000);
	assert.deepEqual(seen.learned, ['pen']);
	const lost = relocation(unknown, 'offline');
	await lost.watch.sample(0);
	await lost.watch.sample(600000);
	assert.deepEqual(lost.located, []);
});

test('a camera that moved is told only to those who asked for outage notices', async () => {
	const { watch, sent, located } = relocation(
		watched({ alarm: { ...alarm, outages: false } }),
		'failed'
	);
	await watch.sample(0);
	await watch.sample(120000);
	assert.equal(located.length, 1);
	assert.deepEqual(sent, []);
	assert.deepEqual(relocationNotice([], []), undefined);
});
