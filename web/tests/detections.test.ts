import assert from 'node:assert/strict';
import { test } from 'node:test';
import { recordingPresets, recordingVerdict } from '../src/lib/detections.ts';
import type { Configuration } from '../src/lib/schema.ts';

test('recordings use their preset color without guessing when different presets share a folder', () => {
	const document: Configuration = {
		config: {
			detectors: [
				{
					detection: { source: ['camera-1'] },
					exporters: { disk: [{ directory: 'visitors' }, { directory: 'shared' }] }
				},
				{
					detection: { source: ['camera-2'] },
					exporters: { disk: [{ directory: 'deliveries' }, { directory: 'shared' }, {}] }
				}
			]
		},
		app: {
			streams: [],
			telegrams: [],
			llms: [],
			detectors: [
				{ label: 'Entrance', preset: 'people' },
				{ label: 'Loading bay', preset: 'vehicles' }
			]
		}
	};
	assert.deepEqual(recordingPresets(document), {
		visitors: 'people',
		deliveries: 'vehicles',
		shared: 'shared'
	});
	document.app.detectors[0].label = 'Renamed entrance';
	assert.equal(recordingPresets(document).visitors, 'people');
});

test('a recording shows who decided its outcome, and a failed AI check is not a verdict', () => {
	const automatic = { archiveStage: 'approved' as const, validated: true };
	const review = {
		validated: true,
		source: 'telegram' as const,
		reviewed_at: '2026-10-03T10:00:00Z'
	};
	assert.equal(
		recordingVerdict({
			archiveStage: 'unvalidated',
			validated: null,
			stage: 'unvalidated',
			review: null,
			validation_error: null
		}),
		null
	);
	assert.deepEqual(
		recordingVerdict({ ...automatic, stage: 'approved', review: null, validation_error: null }),
		{
			source: 'Checked by AI'
		}
	);
	assert.deepEqual(
		recordingVerdict({ ...automatic, stage: 'approved', review, validation_error: null }),
		{
			source: 'Reviewed in Telegram'
		}
	);
	assert.deepEqual(
		recordingVerdict({
			...automatic,
			stage: 'rejected',
			review: { ...review, validated: false, source: 'web' },
			validation_error: 'Timed out'
		}),
		{ source: 'Reviewed by you' }
	);
	assert.deepEqual(
		recordingVerdict({
			archiveStage: 'unvalidated',
			validated: null,
			stage: 'unvalidated',
			review: null,
			validation_error: 'Timed out'
		}),
		{ source: 'Not checked', failure: 'Timed out' }
	);
});

test('false alarms show the actual rejecting step even after manual confirmation', () => {
	const event = {
		archiveStage: 'rejected' as const,
		stage: 'rejected' as const,
		review: null,
		validated: false,
		dino: { decision: 'likely_false' as const, filtered: true }
	};
	assert.deepEqual(recordingVerdict(event), { source: 'Checked by AI' });
	assert.deepEqual(recordingVerdict(event, true), { source: 'Rejected by DINOv2' });
	assert.deepEqual(recordingVerdict({ ...event, dino: { ...event.dino, filtered: false } }, true), {
		source: 'Rejected by VLM'
	});
	const review = { validated: false, reviewed_at: '2026-10-03T10:00:00Z', source: 'web' as const };
	assert.deepEqual(recordingVerdict({ ...event, review }, true), {
		source: 'Reviewed by you',
		original: 'Rejected by DINOv2'
	});
	assert.deepEqual(
		recordingVerdict({ ...event, review, archiveStage: 'unvalidated', validated: null }, true),
		{ source: 'Reviewed by you' }
	);
	assert.deepEqual(
		recordingVerdict({ ...event, stage: 'approved', review: { ...review, validated: true } }, true),
		{ source: 'Reviewed by you' }
	);
});
