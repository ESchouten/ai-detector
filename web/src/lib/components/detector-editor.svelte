<script lang="ts">
	import { resolve } from '$app/paths';
	import CategoryDot from '$lib/components/category-dot.svelte';
	import { onMount, untrack } from 'svelte';
	import { readDetectorChoices, writeDetectorChoices } from '$lib/detector-draft-storage';
	import { toast } from 'svelte-sonner';
	import { Bell, BellRing, Plus } from '@lucide/svelte';
	import CameraSelection from '$lib/components/camera-selection.svelte';
	import ConfirmRemove from '$lib/components/confirm-remove.svelte';
	import * as Dialog from '$lib/components/ui/dialog';
	import NotificationEditor from '$lib/components/notification-editor.svelte';
	import PhoneAlarmEditor from '$lib/components/phone-alarm-editor.svelte';
	import LlmConnectionEditor from '$lib/components/llm-connection-editor.svelte';
	import DetectorVerification from '$lib/components/detector-verification.svelte';
	import SegmentedControl from '$lib/components/segmented-control.svelte';
	import { getLlmConnections, canTestLlm } from '$lib/remote/llm.remote';
	import { Button } from '$lib/components/ui/button';
	import { Input } from '$lib/components/ui/input';
	import { Checkbox } from '$lib/components/ui/checkbox';
	import { Switch } from '$lib/components/ui/switch';
	import * as Field from '$lib/components/ui/field';
	import * as RadioGroup from '$lib/components/ui/radio-group';
	import * as Alert from '$lib/components/ui/alert';
	import {
		chooseConnection,
		choosePreset,
		createDetectorDraft,
		detectorChoices,
		detectorDraftMeta,
		followsPreset,
		lacksQuestion,
		questionPreset,
		restoreDetectorChoices,
		selectTelegram,
		validDetectorDraft,
		type DetectorEdit,
		type DetectorEditProblem,
		type DetectorOptions
	} from '$lib/detector-editor';
	import { detectorSettings, sameTelegram } from '$lib/configuration';
	import { errorMessage, refresh } from '$lib/remote-calls';
	import type { DetectorConfig, DetectorMeta, LlmConnection } from '$lib/schema';
	import {
		deleteDetector,
		getDetectorPreset,
		getDetectors,
		getDetectorPresets,
		saveDetector
	} from '$lib/remote/detector.remote';
	import { getCameras } from '$lib/remote/camera.remote';
	import { getPhoneAlarm, getTelegrams } from '$lib/remote/alerts.remote';
	import { isPhoneAlarm, phoneAlarmExporter } from '$lib/phone-alarm';

	let {
		initial,
		onDone,
		onCancel,
		pending = $bindable(false)
	}: {
		/** The saved detector to edit; without one, a detector is added. */
		initial?: { detector: DetectorConfig; meta: DetectorMeta };
		onDone: () => Promise<void>;
		onCancel?: () => Promise<void>;
		pending?: boolean;
	} = $props();
	// The pages key this editor by detector, so these starting values are read once.
	const saved = untrack(() => initial);
	const originalLabel = saved?.meta.label ?? '';
	let label = $state(originalLabel);
	let suggestedLabel = $state('');
	let detector = $state(createDetectorDraft(saved?.detector));
	let llmLabel = $state(saved?.meta.llmConnection ?? '');
	let addingRecipient = $state(false);
	let addingAlarm = $state(false);
	let addingConnection = $state(false);
	const choices = $derived(
		await Promise.all([
			getCameras(),
			getTelegrams(),
			getDetectorPresets(),
			getLlmConnections(),
			canTestLlm(),
			getDetectors(),
			getPhoneAlarm()
		])
	);
	const cameras = $derived(choices[0]);
	const telegrams = $derived(choices[1]);
	const presets = $derived(choices[2].presets);
	const presetWarning = $derived(choices[2].warning);
	const llms = $derived(choices[3]);
	const canTest = $derived(choices[4]);
	const existingDetectors = $derived(choices[5]);
	const alarm = $derived(choices[6]);
	let suggestValidator = $state(!saved);
	untrack(() => {
		if (!saved && cameras.length === 1) detector.detection.source = [cameras[0].source];
	});
	let keepDelivery = $state(Boolean(saved));
	let error = $state('');
	let preset = $state(saved?.meta.preset ?? '');
	let mode = $state(saved?.meta.mode ?? '');
	let autoUpdate = $state(saved?.meta.autoUpdate !== false);
	let presetSettings = $state(saved ? JSON.stringify(detectorSettings(saved.detector)) : '');
	const matchesPreset = $derived(followsPreset(detector, presetSettings));
	const selectedPreset = $derived(
		matchesPreset ? presets.find((item) => item.id === preset) : undefined
	);
	const modeChoices = $derived([
		{ value: '', label: 'Default' },
		...(selectedPreset?.modes ?? []).map(({ id, name }) => ({ value: id, label: name }))
	]);
	const selectedChannels = $derived(detector.exporters.telegram ?? []);
	const ringsAlarm = $derived(
		(detector.exporters.webhook ?? []).some((item) => isPhoneAlarm(item, alarm.topic))
	);
	function setPhoneAlarm(ring: boolean) {
		const others = (detector.exporters.webhook ?? []).filter(
			(item) => !isPhoneAlarm(item, alarm.topic)
		);
		// Saving names the alarm after the detector, whatever the name is now.
		detector.exporters.webhook = ring
			? [...others, phoneAlarmExporter(alarm.topic, label)]
			: others;
		keepDelivery = true;
	}
	const options = $derived<DetectorOptions>({
		cameras,
		telegrams,
		connections: llms,
		presets,
		usedLabels: existingDetectors
			.filter(({ meta }) => meta.label !== originalLabel)
			.map(({ meta }) => meta.label)
	});
	// The rule being edited, as one value for the functions that change it, and back again.
	function edited(): DetectorEdit {
		return {
			label,
			suggestedLabel,
			detector: $state.snapshot(detector),
			preset,
			mode,
			presetSettings,
			connection: llmLabel
		};
	}
	function show(edit: DetectorEdit) {
		({ label, suggestedLabel, detector, preset, mode, presetSettings } = edit);
		llmLabel = edit.connection;
	}
	const presetDetector = (id: string, presetMode: string) =>
		getDetectorPreset({ id, mode: presetMode });

	const draftKey = `detector-draft:${originalLabel || 'new'}`;
	let draftLoaded = $state(false);
	let restoredDraft = $state(false);
	let initialChoices = '';
	const draftChoices = () =>
		detectorChoices(
			{ label, preset, mode, detector, connection: llmLabel },
			{ cameras, telegrams }
		);

	onMount(() => {
		initialChoices = JSON.stringify(draftChoices());
		async function restore() {
			const draft = readDetectorChoices(draftKey);
			if (!draft) return;
			suggestValidator = false;
			pending = true;
			try {
				const restored = await restoreDetectorChoices(
					edited(),
					draft,
					options,
					{ savedPreset: saved?.meta.preset, keepDelivery },
					presetDetector
				);
				show(restored.edit);
				keepDelivery = true;
				if (restored.problem) showProblem(restored.problem);
				restoredDraft = true;
			} catch {
				writeDetectorChoices(draftKey, null);
			} finally {
				pending = false;
			}
		}
		void restore().finally(() => (draftLoaded = true));
	});
	$effect(() => {
		if (!draftLoaded) return;
		const choices = draftChoices();
		writeDetectorChoices(draftKey, JSON.stringify(choices) === initialChoices ? null : choices);
	});
	function forgetDraft() {
		draftLoaded = false;
		writeDetectorChoices(draftKey, null);
	}

	function showError(cause: unknown, fallback: string) {
		error = errorMessage(cause, fallback);
	}
	function showProblem(problem: DetectorEditProblem) {
		if (problem.kind === 'no-question') error = 'Choose a preset to use its AI check question.';
		else if (problem.kind === 'preset') showError(problem.cause, 'The preset could not be loaded.');
		else showError(problem.cause, 'Could not load the preset question.');
	}

	/** A preset is first chosen with its own settings, in none of its modes. */
	async function loadPreset(id: string, presetMode = '') {
		if (!id) return;
		pending = true;
		error = '';
		try {
			const chosen = { id, mode: presetMode, detector: await presetDetector(id, presetMode) };
			show(
				choosePreset(edited(), chosen, options, {
					keepDelivery,
					suggestConnection: suggestValidator
				})
			);
		} catch (cause) {
			showProblem({ kind: 'preset', cause });
		} finally {
			pending = false;
		}
	}

	async function selectConnection(connection: LlmConnection) {
		pending = true;
		error = '';
		try {
			const template = questionPreset(edited(), presets);
			const question = template ? await presetDetector(template, mode) : undefined;
			show(chooseConnection(edited(), connection, question));
			if (lacksQuestion(detector)) showProblem({ kind: 'no-question' });
		} catch (cause) {
			showProblem({ kind: 'question', cause });
		} finally {
			pending = false;
		}
	}

	function validateSetup() {
		if (detector.yolo && !detector.yolo.model.trim())
			throw new Error('Choose a preset for this detector.');
		if (detector.vlm?.some((step) => step.key != null && !step.prompt.trim())) {
			throw new Error('Choose a preset that supplies an AI check question.');
		}
	}

	async function save() {
		pending = true;
		error = '';
		try {
			validateSetup();
			const valid = validDetectorDraft($state.snapshot(detector));
			const savedLabel = label.trim();
			const connection = llms.find(({ label }) => label === llmLabel);
			await saveDetector({
				original: originalLabel || undefined,
				detector: valid,
				meta: detectorDraftMeta(
					valid,
					savedLabel,
					{ id: preset, mode, settings: presetSettings, autoUpdate },
					connection
				)
			});
			await refresh(getDetectors(), getCameras());
			toast.success(`Detector '${savedLabel}' saved.`);
			forgetDraft();
			await onDone();
		} catch (cause) {
			showError(cause, 'The detector could not be saved.');
		} finally {
			pending = false;
		}
	}

	async function remove() {
		pending = true;
		error = '';
		try {
			await deleteDetector({ label: originalLabel });
			await refresh(getDetectors(), getCameras());
			forgetDraft();
			await onDone();
		} catch (cause) {
			showError(cause, 'The detector could not be removed.');
		} finally {
			pending = false;
		}
	}
</script>

<div class="flex flex-col gap-6">
	{#if restoredDraft}
		<p role="status" class="text-sm text-muted-foreground">
			Your unsaved choices were restored. Review them before saving.
		</p>
	{/if}
	{#if presetWarning}
		<Alert.Root variant="destructive">
			<Alert.Title>Monitoring presets are unavailable</Alert.Title>
			<Alert.Description>
				{presetWarning} You can still edit and save the current configuration.
			</Alert.Description>
		</Alert.Root>
	{/if}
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
					value={matchesPreset ? preset : ''}
					onValueChange={loadPreset}
					disabled={pending || Boolean(presetWarning)}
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
								onChange={(chosen) => loadPreset(preset, chosen)}
								disabled={pending}
							/>
						</div>
					{/if}
					<div class="flex items-center justify-between gap-6 px-4 py-3.5">
						<div class="flex min-w-0 flex-col">
							<label for="detector-auto-update" class="text-sm font-medium">
								Update automatically
							</label>
							<p class="text-sm text-muted-foreground">
								When a newer model is published for this preset, this detector takes it by itself,
								at start and once a day.
							</p>
						</div>
						<Switch id="detector-auto-update" bind:checked={autoUpdate} disabled={pending} />
					</div>
				</div>
			{/if}
			{#if !selectedPreset && (saved || preset)}
				<p class="text-sm text-muted-foreground">
					This detector uses its own settings and does not get new models automatically. Choosing a
					preset replaces them.
				</p>
			{/if}
		</Field.Set>

		<!-- A new detector is named after its preset; ask only once there is a name to change. -->
		{#if originalLabel || preset || label || presetWarning}
			<Field.Field class="max-w-md">
				<Field.Label for="detector-label">Detector name</Field.Label>
				<Input
					id="detector-label"
					bind:value={label}
					required
					disabled={pending}
					placeholder="Example: Calving pen watch"
				/>
			</Field.Field>
		{/if}

		{#if cameras.length}
			<CameraSelection
				{cameras}
				bind:selected={detector.detection.source}
				bind:areas={detector.detection.areas}
				disabled={pending}
			/>
		{:else}
			<Alert.Root>
				<Alert.Title>Add a camera first</Alert.Title>
				<Alert.Description>
					A detector watches cameras you have connected.
					<Button href={resolve('/streams/add')} variant="outline" size="sm" class="mt-2">
						<Plus data-icon="inline-start" aria-hidden="true" />Add cameras
					</Button>
				</Alert.Description>
			</Alert.Root>
		{/if}

		<Field.Set>
			<Field.Legend>
				Messages <span class="font-normal text-muted-foreground">(optional)</span>
			</Field.Legend>
			<Field.Description>
				Send a Telegram message with the footage when this detector sees something.
			</Field.Description>
			{#if telegrams.length}
				<div class="panel divide-y overflow-hidden">
					{#each telegrams as channel, index (channel.label)}
						<label
							for={`channel-${index}`}
							class="flex cursor-pointer items-center gap-3 px-4 py-3 transition-colors hover:bg-accent/60"
						>
							<Checkbox
								id={`channel-${index}`}
								disabled={pending}
								checked={selectedChannels.some((item) => sameTelegram(item, channel))}
								onCheckedChange={(checked) => {
									detector.exporters.telegram = selectTelegram(selectedChannels, channel, checked);
									keepDelivery = true;
								}}
							/>
							<span class="text-sm font-medium">{channel.label}</span>
						</label>
					{/each}
				</div>
			{/if}
			<Button
				variant="outline"
				class="self-start"
				disabled={pending}
				onclick={() => (addingRecipient = true)}
			>
				<Bell data-icon="inline-start" aria-hidden="true" />{telegrams.length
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
						disabled={pending}
						checked={ringsAlarm}
						onCheckedChange={setPhoneAlarm}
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
					disabled={pending}
					onclick={() => (addingAlarm = true)}
				>
					<BellRing data-icon="inline-start" aria-hidden="true" />Connect ntfy
				</Button>
			{/if}
		</Field.Set>

		{#if detector.dino && !detector.vlm?.some((step) => step.key != null)}
			<div class="panel flex items-center justify-between gap-6 px-4 py-3.5">
				<div class="flex min-w-0 flex-col gap-1">
					<label class="text-sm font-medium" for="dino-filter">Filter alerts with DINOv2</label>
					<p class="text-sm text-muted-foreground">
						DINOv2 compares detections locally with recordings you reviewed on this camera. Leave
						filtering off to check its advice first. Filtering can hide real events.
					</p>
				</div>
				<Switch
					id="dino-filter"
					disabled={pending}
					checked={detector.dino.mode === 'filter'}
					onCheckedChange={(checked) => {
						if (detector.dino) detector.dino.mode = checked ? 'filter' : 'observe';
					}}
				/>
			</div>
		{/if}

		<DetectorVerification
			bind:detector
			bind:connectionLabel={llmLabel}
			connections={llms}
			disabled={pending}
			addConnection={() => (addingConnection = true)}
			{selectConnection}
			onChoose={() => (suggestValidator = false)}
		/>

		{#if error}
			<Alert.Root variant="destructive">
				<Alert.Title>Could not update detector</Alert.Title>
				<Alert.Description>{error}</Alert.Description>
			</Alert.Root>
		{/if}
		<div class="flex flex-wrap gap-3">
			<Button type="submit" disabled={pending || !detector.detection.source.length}>
				{pending ? 'Saving…' : 'Save detector'}
			</Button>
			{#if onCancel}
				<Button
					onclick={async () => {
						forgetDraft();
						await onCancel?.();
					}}
					disabled={pending}
					variant="outline">Cancel</Button
				>
			{/if}
		</div>

		{#if originalLabel}
			<ConfirmRemove
				trigger="Remove this detector…"
				title={`Remove “${originalLabel}”?`}
				description="This stops this detector on all of its cameras. Other detectors, camera connections and saved recordings are kept. This cannot be undone."
				keep="Keep detector"
				confirm="Remove detector"
				disabled={pending}
				onConfirm={remove}
			/>
		{/if}
	</form>
</div>

<Dialog.Root bind:open={addingConnection}>
	<Dialog.Content class="max-h-[90dvh] overflow-y-auto sm:max-w-xl">
		<Dialog.Header>
			<Dialog.Title>Connect AI check</Dialog.Title>
			<Dialog.Description>
				Your detector changes stay here until you save the detector.
			</Dialog.Description>
		</Dialog.Header>
		<LlmConnectionEditor
			{canTest}
			onSaved={async (connection) => {
				await selectConnection(connection);
				addingConnection = false;
			}}
			onCancel={() => (addingConnection = false)}
		/>
	</Dialog.Content>
</Dialog.Root>

<Dialog.Root bind:open={addingRecipient}>
	<Dialog.Content class="max-h-[90dvh] overflow-y-auto sm:max-w-xl">
		<Dialog.Header>
			<Dialog.Title>Connect Telegram</Dialog.Title>
			<Dialog.Description>
				Your detector changes stay here until you save the detector.
			</Dialog.Description>
		</Dialog.Header>
		<NotificationEditor
			inline
			onSaved={(recipient) => {
				detector.exporters.telegram = selectTelegram(selectedChannels, recipient, true);
				keepDelivery = true;
				addingRecipient = false;
			}}
			onCancel={() => (addingRecipient = false)}
		/>
	</Dialog.Content>
</Dialog.Root>

<Dialog.Root bind:open={addingAlarm}>
	<Dialog.Content class="max-h-[90dvh] overflow-y-auto sm:max-w-xl">
		<Dialog.Header>
			<Dialog.Title>Connect ntfy</Dialog.Title>
			<Dialog.Description>
				A loud alarm on your phone for each detection, also at night. Your detector changes stay
				here until you save the detector.
			</Dialog.Description>
		</Dialog.Header>
		<PhoneAlarmEditor
			inline
			onSaved={() => {
				setPhoneAlarm(true);
				addingAlarm = false;
			}}
			onCancel={() => (addingAlarm = false)}
		/>
	</Dialog.Content>
</Dialog.Root>
