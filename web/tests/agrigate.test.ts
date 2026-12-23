import assert from 'node:assert/strict';
import os from 'node:os';
import { test } from 'node:test';
import { agrigatePlaces, findAgrigate, hostsToAsk } from '../src/lib/server/agrigate.ts';
import { server } from './support/http.ts';

test("Agrigate's places are listed with what they are and who was there last, or it is said why not", async (t) => {
	const requests: { url: string; init: RequestInit }[] = [];
	const robot = { id: '10.4.1.102', name: 'Robot 2', kind: 'milkingRobot' };
	const animal = { number: '73', name: 'JANNA 4', since: 1795437955042 };
	let answer: () => Response = () =>
		Response.json({
			places: [
				{ ...robot, driver: 'astronaut', connected: true, animal },
				{ ...robot, name: 'Robot 3', connected: false }
			]
		});
	t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
		requests.push({ url, init });
		return answer();
	});
	const places = [
		{
			name: 'Robot 2',
			kind: 'milkingRobot',
			driver: 'astronaut',
			connected: true,
			last: { name: '73', at: animal.since }
		},
		{ name: 'Robot 3', kind: 'milkingRobot', driver: null, connected: false, last: null }
	];
	assert.deepEqual(
		await agrigatePlaces({ url: 'http://farm.local:8099/', token: 'secret' }),
		places
	);
	assert.equal(requests[0].url, 'http://farm.local:8099/api/identity/places');
	assert.deepEqual(requests[0].init.headers, { Authorization: 'Bearer secret' });

	assert.deepEqual(await agrigatePlaces({}), places);
	assert.equal(requests[1].url, 'http://localhost:8099/api/identity/places');
	assert.deepEqual(requests[1].init.headers, {});

	answer = () => Response.json({ error: 'unauthorized' }, { status: 401 });
	assert.equal(await agrigatePlaces({}), 'token');
	for (const other of [
		() => new Response('Not found', { status: 404 }),
		() => {
			throw new TypeError('fetch failed');
		}
	]) {
		answer = other;
		assert.equal(await agrigatePlaces({}), 'unreachable');
	}
});

test('a farm service on the network is found by its server name, also when it asks for a token', async (t) => {
	const farm = (status: number) =>
		server(t, (_request, response) => {
			response.setHeader('Server', 'agrigate-farm Python/3.12.3');
			response.writeHead(status).end('{}');
		});
	const port = (address: string) => Number(new URL(address).port);
	const open = port(await farm(200));
	const guarded = port(await farm(401));
	const other = port(
		await server(t, (_request, response) => response.end('<html>A printer</html>'))
	);
	assert.deepEqual(await findAgrigate(['127.0.0.1'], open), [
		{ url: `http://127.0.0.1:${open}`, token: false }
	]);
	assert.deepEqual(await findAgrigate(['127.0.0.1'], guarded), [
		{ url: `http://127.0.0.1:${guarded}`, token: true }
	]);
	assert.deepEqual(await findAgrigate(['127.0.0.1'], other), []);
	assert.deepEqual(await findAgrigate(['127.0.0.1'], 1), []);
});

test('each address is asked once when two connections share a network, and this computer only as localhost', (t) => {
	const connection = (address: string) => [{ address, family: 'IPv4', internal: false }];
	t.mock.method(os, 'networkInterfaces', () => ({
		ethernet: connection('192.168.1.5'),
		wifi: connection('192.168.1.6')
	}));
	const hosts = hostsToAsk();
	assert.equal(hosts[0], 'localhost');
	assert.equal(hosts.length, 253);
	assert.equal(new Set(hosts).size, 253);
	assert.ok(!hosts.includes('192.168.1.5') && !hosts.includes('192.168.1.6'));
});
