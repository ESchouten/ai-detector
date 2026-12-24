import assert from 'node:assert/strict';
import type { IncomingMessage } from 'node:http';
import os from 'node:os';
import { test, type TestContext } from 'node:test';
import type { Contract } from '../src/lib/generated/contract.ts';
import { readable } from '../src/lib/facts.ts';
import { Agrigate, findAgrigate, hostsToAsk } from '../src/lib/server/providers/agrigate.ts';
import { followProviders } from '../src/lib/server/providers/following.ts';
import { server } from './support/http.ts';

const token = 'farm-secret';

/** Agrigate as it answers: what it has at each address, and 404 elsewhere. */
async function agrigate(t: TestContext, has: Record<string, (query: URLSearchParams) => unknown>) {
	const asked: string[] = [];
	const url = await server(t, async (request: IncomingMessage, response) => {
		const { pathname, searchParams } = new URL(request.url!, 'http://farm');
		asked.push(request.url!);
		const answer = (status: number, body: unknown) =>
			response.writeHead(status, { 'Content-Type': 'application/json' }).end(JSON.stringify(body));
		if (request.headers.authorization !== `Bearer ${token}`)
			return answer(401, { error: 'unauthorized' });
		if (!(pathname in has)) return answer(404, { error: 'notFound' });
		answer(200, await has[pathname](searchParams));
	});
	return { url, asked };
}

const at = '2026-12-21T18:28:51.042Z';
const robot = { id: 't4c.102', name: 'Robot 2', kind: 'milkingRobot' };

/** A farm, as Agrigate tells of it. */
const farm = {
	'/api/machines': () => ({
		machines: [
			{
				...robot,
				identifies: true,
				online: true,
				animal: { number: '73', name: 'JANNA 4', since: at },
				sources: [{ source: 't4c', id: '102' }]
			},
			{
				...robot,
				name: 'Robot 3',
				identifies: true,
				online: false,
				animal: null,
				// The robot itself tells too.
				sources: [{ source: 'astronaut-2' }, { source: 't4c' }]
			},
			{
				id: 'discovery',
				name: 'Barn',
				kind: 'manureRobot',
				identifies: false,
				online: true,
				sources: []
			}
		]
	}),
	'/api/events': () => ({
		events: [
			{
				seq: 5,
				time: at,
				kind: 'identified',
				machine: robot,
				animal: { number: '73', name: null }
			},
			{ seq: 6, time: at, kind: 'state', machine: robot, animal: null, state: 'working' },
			{ seq: 7, time: at, kind: 'visitEnded', machine: robot, animal: null },
			{ seq: 8, kind: 'refused' },
			{ seq: 9, time: at, kind: 'refused', machine: robot, animal: { number: null, name: 'JANNA' } }
		],
		last: 9
	}),
	'/api/animals': () => ({
		animals: [
			{
				number: '45',
				lifeNumber: 'NL 673122467 5',
				workNumber: null,
				lactation: 3,
				daysInMilk: 62,
				reproduction: 'inseminated',
				daysSinceInsemination: 21
			},
			{ number: '87', lifeNumber: null, workNumber: '7', reproduction: 'pregnant' },
			{ number: null, lifeNumber: 'NL 673125555 5', workNumber: null }
		]
	})
};
/** Its animals as a detector is told of them. */
const herd = [
	{
		name: '45',
		numbers: [],
		long_numbers: ['NL673122467'],
		facts: {
			inseminated: 'Inseminated 21 days ago',
			production: '62 days in milk',
			lactation: 'Lactation 3'
		}
	},
	{ name: '87', numbers: ['7'], long_numbers: [], facts: { fertility: 'Pregnant' } }
];

test('Agrigate tells of its places, what happens there, and its herd', async (t) => {
	const { url, asked } = await agrigate(t, farm);
	const signal = new AbortController().signal;
	const provider = new Agrigate({ url: `${url}/`, token });
	assert.deepEqual(await provider.places(), [
		{
			name: 'Robot 2',
			kind: 'Milking robot',
			program: 'T4C / Horizon',
			connected: true,
			last: { name: '73', at: Date.parse(at) }
		},
		{ name: 'Robot 3', kind: 'Milking robot', program: null, connected: false, last: null }
	]);
	assert.deepEqual(await provider.happened(signal), [
		{ at, place: 'Robot 2', what: 'identified', individual: '73' },
		{ at, place: 'Robot 2', what: 'visit_ended', individual: null },
		{ at, place: 'Robot 2', what: 'refused', individual: 'JANNA' }
	]);
	assert.deepEqual(await provider.individuals(signal), herd);

	// It goes on after what it heard.
	asked.length = 0;
	await provider.happened(signal);
	assert.deepEqual(asked, ['/api/events?after=9&wait=30']);
});

test('it is said why Agrigate gives no answer, without its address or its token', async (t) => {
	const { url } = await agrigate(t, farm);
	const refused = new Agrigate({ url, token: 'another' }).places();
	await assert.rejects(refused, { problem: 'token', message: 'it refuses the token' });

	const other = await server(t, (_request, response) => response.end('<html>A printer</html>'));
	const nothing = await server(t, (_request, response) => response.writeHead(404).end());
	for (const url of [other, nothing, 'http://127.0.0.1:1'])
		await assert.rejects(new Agrigate({ url, token }).places(), (error: Error) => {
			assert.equal((error as Error & { problem: string }).problem, 'unreachable');
			assert.doesNotMatch(error.message, /127\.0\.0\.1|farm-secret/);
			return true;
		});
});

test('what Agrigate knows of a cow is read in its order, without what is not known', async (t) => {
	const { url } = await agrigate(t, {
		'/api/animals/73': () => ({
			number: '73',
			name: 'JANNA 4',
			responder: '1000073',
			lactation: 3,
			calvingDate: '2026-11-12',
			daysInMilk: 41,
			reproduction: 'inseminated',
			daysSinceInsemination: 1,
			expectedCalving: null,
			heats: []
		}),
		// Nobody is called that; it is the transponder of 73.
		'/api/animals/1000073': () => ({ number: '73', lactation: 3 }),
		'/api/animals/9': () => ({ number: '9', reproduction: 'unknown' })
	});
	const provider = new Agrigate({ url, token });
	const facts = (await provider.facts('73')).map((fact) => ({
		name: fact.name,
		text: readable(fact)
	}));
	assert.deepEqual(facts, [
		{ name: 'Name', text: 'JANNA 4' },
		{ name: 'Lactation number', text: '3' },
		{ name: 'Last calving', text: 'November 12, 2026' },
		{ name: 'Since calving', text: '41 days' },
		{ name: 'Fertility', text: 'Inseminated' },
		{ name: 'Since last insemination', text: '1 day' }
	]);
	assert.deepEqual(await provider.facts('9'), []);
	assert.deepEqual(await provider.facts('1000073'), []);
	await assert.rejects(provider.facts('412'), { message: 'status 404' });
});

test('an alert can tell where a cow is between two calvings', async (t) => {
	const calving = { expectedCalving: '2027-01-15', daysSinceInsemination: 258 };
	const cows = [
		{ production: 'dry', daysInMilk: 340, reproduction: 'pregnant', pregnantDays: 258, ...calving },
		// She was inseminated for the calf she has now.
		{
			production: 'milking',
			daysInMilk: 4,
			reproduction: 'open',
			daysSinceInsemination: 284,
			inseminationsThisLactation: 0
		},
		{
			production: 'milking',
			daysInMilk: 90,
			reproduction: 'open',
			daysSinceInsemination: 40,
			inseminationsThisLactation: 1
		},
		{ production: 'young', reproduction: 'inseminated' },
		{ production: 'unknown', reproduction: 'unknown' }
	];
	const { url } = await agrigate(t, {
		'/api/animals': () => ({ animals: cows.map((cow, index) => ({ number: `${index}`, ...cow })) })
	});
	const told = await new Agrigate({ url, token }).individuals(new AbortController().signal);
	assert.deepEqual(
		told.map(({ facts }) => facts),
		[
			{
				production: 'Dry',
				fertility: '258 days pregnant',
				expected_calving: 'Expected to calve on January 15, 2027'
			},
			{ production: '4 days in milk', fertility: 'Not inseminated' },
			{
				production: '90 days in milk',
				fertility: 'Not pregnant',
				inseminated: 'Inseminated 40 days ago'
			},
			{ production: 'Young stock', fertility: 'Inseminated' },
			{}
		]
	);
});

test('a detector is told whom a connected system knows and what happens there, until it stops', async (t) => {
	let animals = farm['/api/animals'];
	const waiting = Promise.withResolvers<unknown>();
	t.after(() => waiting.resolve({ events: [], last: 9 }));
	const { url, asked } = await agrigate(t, {
		'/api/animals': () => animals(),
		'/api/events': (query) => (query.get('after') === '0' ? farm['/api/events']() : waiting.promise)
	});
	const told: Contract['happened' | 'known'][] = [];
	const log: string[] = [];
	const stopped = new AbortController();
	t.after(() => stopped.abort());
	followProviders(
		{ providers: { agrigate: { url, token } } },
		told.push.bind(told),
		log.push.bind(log),
		stopped.signal
	);
	// Before the first answer nobody is known, so what is read is nobody's name.
	assert.deepEqual(told, [{ type: 'known', provider: 'agrigate', kind: 'cow', individuals: [] }]);
	await t.waitFor(() => assert.equal(told.length, 3));
	const [known, happened] = [
		told.findLast(({ type }) => type === 'known'),
		told.find(({ type }) => type === 'happened')
	];
	assert.deepEqual(known, {
		type: 'known',
		provider: 'agrigate',
		kind: 'cow',
		individuals: herd
	});
	assert.equal(happened?.type === 'happened' && happened.events.length, 3);
	assert.deepEqual(log.toSorted(), [
		'Agrigate says who is at which place',
		'Agrigate says who there are'
	]);
	await t.waitFor(() => assert.ok(asked.includes('/api/events?after=9&wait=30')));
	stopped.abort();
	animals = () => assert.fail('asked after the detector stopped');
	waiting.resolve(farm['/api/events']());
	await new Promise((resolve) => setTimeout(resolve, 20));
	assert.equal(told.length, 3);
	assert.equal(log.length, 2);

	followProviders(
		{},
		() => assert.fail(),
		() => assert.fail(),
		new AbortController().signal
	);
});

test('a system that stops answering is asked again, and that is said once', async (t) => {
	t.mock.timers.enable({ apis: ['setTimeout'] });
	const answers: (() => Response)[] = [];
	t.mock.method(globalThis, 'fetch', async (url: string) => {
		if (!url.includes('/api/events')) return Response.json({ animals: [] });
		const answer = answers.shift();
		return answer ? answer() : new Promise(() => {});
	});
	const away = () => {
		throw new TypeError('fetch failed');
	};
	const refuses = () => Response.json({ error: 'unauthorized' }, { status: 401 });
	answers.push(away, away, refuses, () => Response.json({ events: [], last: 1 }));
	const log: string[] = [];
	const stopped = new AbortController();
	t.after(() => stopped.abort());
	followProviders(
		{ providers: { agrigate: { url: 'http://farm' } } },
		() => {},
		(line) => {
			if (line.includes('place')) log.push(line);
		},
		stopped.signal
	);
	const next = async (milliseconds: number, left: number) => {
		for (let turn = 0; turn < 20; turn++) await Promise.resolve();
		await new Promise(setImmediate);
		t.mock.timers.tick(milliseconds);
		await new Promise(setImmediate);
		assert.equal(answers.length, left);
	};
	await next(4999, 3);
	await next(1, 2);
	await next(5000, 1);
	// A wrong token is not tried as often: Agrigate would stop listening for a while.
	await next(5000, 1);
	await next(55_000, 0);
	assert.deepEqual(log, [
		'Agrigate does not say who is at which place (no answer)',
		'Agrigate does not say who is at which place (it refuses the token)',
		'Agrigate says who is at which place'
	]);
});

test('Agrigate on the network is found by what it says of itself, also when it asks for a token', async (t) => {
	const port = async (status: number, body: string): Promise<number> =>
		Number(
			new URL(await server(t, (_request, response) => response.writeHead(status).end(body))).port
		);
	const [open, guarded, printer, other] = await Promise.all([
		port(200, '{"service": "agrigate", "api": 3}'),
		port(401, '{"error": "unauthorized"}'),
		port(200, '<html>A printer</html>'),
		port(401, '{"message": "Log in"}')
	]);
	assert.deepEqual(await findAgrigate(['127.0.0.1'], [open, guarded, printer, other, 1]), [
		{ url: `http://127.0.0.1:${open}`, token: false },
		{ url: `http://127.0.0.1:${guarded}`, token: true }
	]);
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
