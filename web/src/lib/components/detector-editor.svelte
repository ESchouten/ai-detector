<script lang="ts">
	import CategoryDot from '#lib/components/category-dot.svelte';
	import { onMount, untrack } from 'svelte';
	import { toast } from 'svelte-sonner';
	import { page } from '$app/state';
	import { Bell, BellRing } from '@lucide/svelte';
	import CameraSelection from '#lib/components/camera-selection.svelte';
	import ConfirmRemove from '#lib/components/confirm-remove.svelte';
	import * as Dialog from '#lib/components/ui/dialog/index.ts';
	import NotificationEditor from '#lib/components/notification-editor.svelte';
	import PhoneAlarmEditor from '#lib/components/phone-alarm-editor.svelte';
	import AiConnectionEditor from '#lib/components/ai-connection-editor.svelte';
	import DetectorVerification from '#lib/components/detector-verification.svelte';
	import ErrorAlert from '#lib/components/error-alert.svelte';
	import SegmentedControl from '#lib/components/segmented-control.svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import { Input } from '#lib/components/ui/input/index.ts';
	import { Checkbox } from '#lib/components/ui/checkbox/index.ts';
	import { Switch } from '#lib/components/ui/switch/index.ts';
	import * as Field from '#lib/components/ui/field/index.ts';
	import * as RadioGroup from '#lib/components/ui/radio-group/index.ts';
	import { askThrough } from '#lib/ai-check.ts';
	import { alertsTo, type WithId } from '#lib/configuration.ts';
	import { readDraft, restoreDraft, writeDraft } from '#lib/detector-draft.ts';
	import {
		changedSince,
		choosePreset,
		detectorClasses,
		lookingFor,
		newDetector
	} from '#lib/detector-editor.ts';
	import { Attempt } from '#lib/hooks/attempt.svelte.ts';
	import { wordsFor } from '#lib/kinds.ts';
	import { refresh } from '#lib/remote-calls.ts';
	import type { DetectorConfig } from '#lib/schema.ts';
	import { version } from '#lib/version.ts';
	import { getAlarm, getRecipients } from '#lib/remote/alerts.remote.ts';
	import { getConnections } from '#lib/remote/ai-connections.remote.ts';
	import { getCameras } from '#lib/remote/camera.remote.ts';
	import {
		deleteDetector,
		getDetectorPreset,
		getDetectors,
		getDetectorPresets,
		saveDetector
	} from '#lib/remote/detector.remote.ts';

	let {
		initial,
		onDone,
		onCancel,
		saving = new Attempt()
	}: {
		/** The saved detector to edit; without one, a detector is added. */
		initial?: WithId<DetectorConfig> & { identity: boolean };
		onDone: () => Promise<void>;
		onCancel: () => Promise<void>;
		/** Shared with a page that shows more than this editor. */
		saving?: Attempt;
	} = $props();
	const [cameras, recipients, { presets, warning }, connections, detectors, alarm] = $derived(
		await Promise.all([
			getCameras(),
			getRecipients(),
			getDetectorPresets(),
			getConnections(),
			getDetectors(),
			getAlarm()
		])
	);
	// The pages key this editor by detector, so these starting values are read once.
	const { id, identity, ...opened } = untrack(
		() => initial ?? { ...newDetector(), id: undefined, identity: false }
	);
	untrack(() => {
		if (!id && cameras.length === 1) opened.cameras = { [cameras[0].id]: {} };
	});
	let detector = $state.raw<DetectorConfig>(opened);
	/** What the dialog connects; kept while that closes. */
	let connecting = $state<'ai' | 'telegram' | 'alarm'>('ai');
	let connectOpen = $state(false);
	const connectTitles = {
		ai: 'Connect AI check',
		telegram: 'Connect Telegram',
		alarm: 'Connect ntfy'
	};
	function connect(what: typeof connecting) {
		connecting = what;
		connectOpen = true;
	}
	/** Until a person chose, a new detector's question is asked when there is one connection. */
	let suggestCheck = $state(!id);
	const selectedPreset = $derived(presets.find((item) => item.id === detector.preset?.id));
	const mode = $derived(detector.preset?.mode ?? '');
	const modeChoices = $derived([
		{ value: '', label: 'Default' },
		...(selectedPreset?.modes ?? []).map(({ id, name }) => ({ value: id, label: name }))
	]);
	const classes = $derived(
		detectorClasses(detector).map((name) => ({
			name,
			label: wordsFor(page.data.kinds, detector.kind ?? undefined).ofClass(name),
			on: !detector.classes_off?.includes(name)
		}))
	);
	/** A detector that looks for nothing is no detector, so the last one stays on. */
	const lastOn = $derived(classes.filter(({ on }) => on).length === 1);
	function deliver(exporters: Partial<DetectorConfig['exporters']>) {
		detector = { ...detector, exporters: { ...detector.exporters, ...exporters } };
	}
	function alertRecipient(recipient: string, alerted: boolean) {
		const others = detector.exporters.telegram.filter((alert) => alert.recipient !== recipient);
		deliver({ telegram: alerted ? [...others, { recipient }] : others });
	}

	// A version may keep detectors in another form, so each has drafts of its own.
	const draftKey = `detector-draft:${version}:${id ?? 'new'}`;
	let draftLoaded = $state(false);
	let restoredDraft = $state(false);
	onMount(() => {
		const draft = readDraft(draftKey);
		if (draft) {
			const ids = (entries: { id: string }[]) => entries.map(({ id }) => id);
			detector = restoreDraft(draft, opened, {
				cameras: ids(cameras),
				recipients: ids(recipients),
				connections: ids(connections),
				alarm: alarm.saved
			});
			suggestCheck = false;
			restoredDraft = true;
		}
		draftLoaded = true;
	});
	$effect(() => {
		if (draftLoaded) writeDraft(draftKey, detector === opened ? null : detector);
	});
	function forgetDraft() {
		draftLoaded = false;
		writeDraft(draftKey, null);
	}

	/** A preset is first chosen with its own settings, in none of its modes. */
	const loadPreset = (chosen: string, mode = '') =>
		saving.run(async () => {
			const preset = await getDetectorPreset({ id: chosen, mode });
			detector = choosePreset(preset, {
				detector,
				added: !id,
				presets,
				names: detectors.filter((other) => other.id !== id).map(({ name }) => name),
				suggested: suggestCheck && connections.length === 1 ? connections[0].id : undefined
			});
		}, 'The preset could not be loaded.');
	const save = () =>
		saving.run(async () => {
			if (!id && !detector.preset) throw new Error('Choose a preset for this detector.');
			const name = detector.name.trim();
			await saveDetector({ id, detector: { ...detector, name } });
			await refresh(getDetectors(), getCameras());
			toast.success(`Detector '${name}' saved.`);
			forgetDraft();
			await onDone();
		}, 'The detector could not be saved.');
	const remove = (saved: string) =>
		saving.run(async () => {
			await deleteDetector(saved);
			await refresh(getDetectors(), getCameras());
			forgetDraft();
			await onDone();
		}, 'The detector could not be removed.');
</script>

<div class="flex flex-col gap-6">
	{#if restoredDraft}
		<p role="status" class="text-sm text-muted-foreground">
			Your unsaved choices were restored. Review them before saving.
		</p>
	{/if}
	<ErrorAlert
		title="Monitoring presets are unavailable"
		message={warning && `${warning} You can still edit and save the current configuration.`}
	/>
	<form
		class="flex flex-col gap-8"
		onsubmit={(event) => {
			event.preventDefault();
			void save();
		}}
	>
		<Field.Set>
			<Field.Legend>What do you want to detect?</Field.Legend>
			<Field.Description>
				Choose a preset. It supplies everything needed to recognize that kind of event.
			</Field.Description>
			{#if presets.length}
				<RadioGroup.Root
					value={selectedPreset?.id ?? ''}
					onValueChange={(chosen) => void loadPreset(chosen)}
					disabled={saving.pending || Boolean(warning)}
					aria-label="Preset"
					class="grid gap-3 sm:grid-cols-2"
				>
					{#each presets as item (item.id)}
						<label
							for={`preset-${item.id}`}
							class="flex cursor-pointer items-center gap-3 rounded-xl border bg-card px-4 py-3.5 transition-colors hover:bg-accent has-disabled:cursor-default has-disabled:opacity-60 has-data-[state=checked]:border-primary has-data-[state=checked]:bg-primary/5"
						>
							<RadioGroup.Item id={`preset-${item.id}`} value={item.id} />
							<span class="min-w-0 flex-1 text-sm font-medium">{item.name}</span>
							<CategoryDot seed={item.id} />
						</label>
					{/each}
				</RadioGroup.Root>
			{/if}
			{#if selectedPreset}
				<div class="panel divide-y">
					{#if selectedPreset.modes}
						<div class="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 px-4 py-3.5">
							<p class="text-sm font-medium">Mode</p>
							<SegmentedControl
								label="Mode"
								options={modeChoices}
								value={mode}
								onChange={(mode) => void loadPreset(selectedPreset.id, mode)}
								disabled={saving.pending}
							/>
						</div>
					{/if}
					<div class="flex items-center justify-between gap-6 px-4 py-3.5">
						<div class="flex min-w-0 flex-col">
							<label for="detector-auto-update" class="text-sm font-medium">
								Update automatically
							</label>
							<p class="text-sm text-muted-foreground">
								When a newer model is published for this preset, this detector takes it
								automatically, at start and once a day.
							</p>
						</div>
						<Switch
							id="detector-auto-update"
							checked={detector.preset?.auto_update !== false}
							onCheckedChange={(auto_update) => {
								if (detector.preset)
									detector = { ...detector, preset: { ...detector.preset, auto_update } };
							}}
							disabled={saving.pending}
						/>
					</div>
					{#if changedSince(detector)}
						<div class="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 px-4 py-3.5">
							<div class="flex min-w-0 flex-1 basis-64 flex-col">
								<p class="text-sm font-medium">Changed settings</p>
								<p class="text-sm text-muted-foreground">
									Settings changed under Advanced stay as they are. All others follow the preset.
								</p>
							</div>
							<Button
								variant="outline"
								disabled={saving.pending || Boolean(warning)}
								onclick={() => void loadPreset(selectedPreset.id, mode)}
							>
								Use preset settings
							</Button>
						</div>
					{/if}
				</div>
			{/if}
			{#if !selectedPreset && id}
				<p class="text-sm text-muted-foreground">
					This detector uses its own settings and does not get new models automatically. Choosing a
					preset replaces them.
				</p>
			{/if}
		</Field.Set>

		{#if classes.length > 1}
			<Field.Set>
				<Field.Legend>What should it look for?</Field.Legend>
				<Field.Description>
					What you switch off is not recorded and gives no alerts.
				</Field.Description>
				<div class="panel divide-y overflow-hidden">
					{#each classes as { name, label, on } (name)}
						<label
							for={`class-${name}`}
							class="flex cursor-pointer items-center gap-3 px-4 py-3 transition-colors hover:bg-accent/60"
						>
							<Checkbox
								id={`class-${name}`}
								disabled={saving.pending || (on && lastOn)}
								checked={on}
								onCheckedChange={(checked) => (detector = lookingFor(detector, name, checked))}
							/>
							<span class="text-sm font-medium">{label}</span>
						</label>
					{/each}
				</div>
			</Field.Set>
		{/if}

		<!-- A new detector is named after its preset; ask only once there is a name to change. -->
		{#if id || detector.preset}
			<Field.Field class="max-w-md">
				<Field.Label for="detector-name">Detector name</Field.Label>
				<Input
					id="detector-name"
					bind:value={() => detector.name, (name) => (detector = { ...detector, name })}
					required
					disabled={saving.pending}
					placeholder="Example: Calving pen watch"
				/>
			</Field.Field>
		{/if}

		<CameraSelection
			{cameras}
			bind:watched={() => detector.cameras, (cameras) => (detector = { ...detector, cameras })}
			disabled={saving.pending}
		/>

		<Field.Set>
			<Field.Legend>
				Messages <span class="font-normal text-muted-foreground">(optional)</span>
			</Field.Legend>
			<Field.Description>
				Send a Telegram message with the footage when this detector sees something.
			</Field.Description>
			{#if recipients.length}
				<div class="panel divide-y overflow-hidden">
					{#each recipients as recipient (recipient.id)}
						<label
							for={`alert-${recipient.id}`}
							class="flex cursor-pointer items-center gap-3 px-4 py-3 transition-colors hover:bg-accent/60"
						>
							<Checkbox
								id={`alert-${recipient.id}`}
								disabled={saving.pending}
								checked={alertsTo(detector, recipient.id)}
								onCheckedChange={(checked) => alertRecipient(recipient.id, checked)}
							/>
							<span class="text-sm font-medium">{recipient.name}</span>
						</label>
					{/each}
				</div>
			{/if}
			<Button
				variant="outline"
				class="self-start"
				disabled={saving.pending}
				onclick={() => connect('telegram')}
			>
				<Bell data-icon="inline-start" aria-hidden="true" />{recipients.length
					? 'Connect another phone or group'
					: 'Connect Telegram'}
			</Button>
		</Field.Set>

		<Field.Set>
			<Field.Legend>
				Alarm <span class="font-normal text-muted-foreground">(optional)</span>
			</Field.Legend>
			<Field.Description>
				Ring your phone loudly through the free ntfy app, also at night, with a picture.
			</Field.Description>
			{#if alarm.saved}
				<label
					for="phone-alarm"
					class="panel flex cursor-pointer items-center gap-3 px-4 py-3 transition-colors hover:bg-accent/60"
				>
					<Checkbox
						id="phone-alarm"
						disabled={saving.pending}
						checked={detector.exporters.alarm}
						onCheckedChange={(alarm) => deliver({ alarm })}
					/>
					<span class="flex flex-col">
						<span class="text-sm font-medium">Ring the phone alarm</span>
						<span class="text-sm text-muted-foreground">A loud alarm through the ntfy app.</span>
					</span>
				</label>
			{:else}
				<Button
					variant="outline"
					class="self-start"
					disabled={saving.pending}
					onclick={() => connect('alarm')}
				>
					<BellRing data-icon="inline-start" aria-hidden="true" />Connect ntfy
				</Button>
			{/if}
		</Field.Set>

		<DetectorVerification
			bind:detector
			{connections}
			disabled={saving.pending}
			addConnection={() => connect('ai')}
			onChoose={() => (suggestCheck = false)}
		/>

		<ErrorAlert title="Could not update detector" message={saving.error} />
		<div class="flex flex-wrap gap-3">
			<Button type="submit" disabled={saving.pending || !Object.keys(detector.cameras).length}>
				{saving.pending ? 'Saving…' : 'Save detector'}
			</Button>
			<Button
				onclick={async () => {
					forgetDraft();
					await onCancel();
				}}
				disabled={saving.pending}
				variant="outline"
			>
				Cancel
			</Button>
		</div>

		{#if id}
			<ConfirmRemove
				trigger="Remove this detector…"
				title={`Remove “${opened.name}”?`}
				description="This stops this detector on all of its cameras. Other detectors, camera connections and saved recordings are kept. This cannot be undone."
				keep="Keep detector"
				confirm="Remove detector"
				disabled={saving.pending}
				onConfirm={() => remove(id)}
			/>
		{/if}
	</form>
</div>

<Dialog.Root bind:open={connectOpen}>
	<Dialog.Content class="max-h-[90dvh] overflow-y-auto sm:max-w-xl">
		<Dialog.Header>
			<Dialog.Title>{connectTitles[connecting]}</Dialog.Title>
			<Dialog.Description>
				{#if connecting === 'alarm'}
					A loud alarm on your phone for each detection, also at night. Your detector changes stay
					here until you save the detector.
				{:else}
					Your detector changes stay here until you save the detector.
				{/if}
			</Dialog.Description>
		</Dialog.Header>
		{#if connecting === 'ai'}
			<AiConnectionEditor
				onSaved={(connection) => {
					detector = askThrough(detector, connection);
					connectOpen = false;
				}}
				onCancel={() => (connectOpen = false)}
			/>
		{:else if connecting === 'telegram'}
			<NotificationEditor
				inline
				onSaved={(recipient) => {
					if (!alertsTo(detector, recipient)) alertRecipient(recipient, true);
					connectOpen = false;
				}}
				onCancel={() => (connectOpen = false)}
			/>
		{:else}
			<PhoneAlarmEditor
				inline
				onSaved={() => {
					deliver({ alarm: true });
					connectOpen = false;
				}}
				onCancel={() => (connectOpen = false)}
			/>
		{/if}
	</Dialog.Content>
</Dialog.Root>
