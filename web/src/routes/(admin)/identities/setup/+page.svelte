<script lang="ts">
	import { untrack } from 'svelte';
	import { Plus } from '@lucide/svelte';
	import { goto, refreshAll } from '$app/navigation';
	import { resolve } from '$app/paths';
	import { page } from '$app/state';
	import CameraSelection from '#lib/components/camera-selection.svelte';
	import ConfirmRemove from '#lib/components/confirm-remove.svelte';
	import PageHeader from '#lib/components/page-header.svelte';
	import SegmentedControl from '#lib/components/segmented-control.svelte';
	import * as Alert from '#lib/components/ui/alert/index.ts';
	import { Button } from '#lib/components/ui/button/index.ts';
	import * as Field from '#lib/components/ui/field/index.ts';
	import * as RadioGroup from '#lib/components/ui/radio-group/index.ts';
	import { Switch } from '#lib/components/ui/switch/index.ts';
	import { wordsFor } from '#lib/kinds/index.ts';
	import { errorMessage } from '#lib/remote-calls.ts';
	import type { Watched } from '#lib/schema.ts';
	import {
		getIdentityPresets,
		getIndividualKinds,
		saveIdentity,
		turnOffIdentity
	} from '#lib/remote/identities.remote.ts';

	// Identities are turned on by choosing a preset, as a detector is made from one: its file says
	// what is recognised and with which models, and identities follow that file from then on. A
	// preset can bring the detector that follows the individuals, on the cameras a person chooses.
	const [choice, kinds] = $derived(await Promise.all([getIdentityPresets(), getIndividualKinds()]));
	/** The kind to change, unless this is to follow another one. */
	const kind = $derived(kinds.find(({ id }) => id === page.url.searchParams.get('kind')));
	let preset = $state('');
	let mode = $state('');
	let autoUpdate = $state(true);
	let watched = $state.raw<Watched>({});
	/** Start from how this preset is followed, or else from what most people need. */
	function choose(id: string) {
		const { presets, cameras } = choice;
		const followed = presets.find((preset) => preset.id === id)?.followed;
		preset = id;
		mode = followed?.mode ?? '';
		autoUpdate = followed?.autoUpdate ?? true;

		watched = {
			...(cameras.length === 1 && { [cameras[0].id]: {} }),
			...followed?.watched
		};
	}
	untrack(() => {
		const { presets } = choice;
		const own = presets.find((preset) => preset.kind === kind?.id && preset.followed);
		choose((own ?? (presets.length === 1 ? presets[0] : undefined))?.id ?? '');
	});
	let pending = $state(false);
	let error = $state('');
	const chosen = $derived(choice.presets.find(({ id }) => id === preset));
	const modeChoices = $derived([
		{ value: '', label: 'Default' },
		...(chosen?.modes ?? []).map(({ id, name }) => ({ value: id, label: name }))
	]);
	const back = $derived({
		href: resolve('identities'),
		label: kind?.followed ? kind.name : 'Identities'
	});

	async function save(change: () => Promise<unknown>) {
		pending = true;
		error = '';
		try {
			await change();
			await refreshAll();
			await goto(back.href);
		} catch (cause) {
			error = errorMessage(cause, 'Could not save settings.');
		} finally {
			pending = false;
		}
	}
</script>

<section class="page-narrow">
	<PageHeader {back} title={kind?.followed ? 'Change identities' : wordsFor(chosen?.kind).turnOn} />

	{#if choice.warning}
		<Alert.Root variant="destructive">
			<Alert.Title>Identity presets are unavailable</Alert.Title>
			<Alert.Description>{choice.warning}</Alert.Description>
		</Alert.Root>
	{/if}
	<form
		class="flex flex-col gap-8"
		onsubmit={(event) => {
			event.preventDefault();
			void save(() =>
				saveIdentity({
					id: preset,
					mode,
					autoUpdate,
					watched: chosen?.cameras ? watched : undefined
				})
			);
		}}
	>
		<Field.Set>
			<Field.Legend>Who do you want to recognise?</Field.Legend>
			<Field.Description>
				Choose a preset. It supplies everything needed to follow them and keep their pictures.
			</Field.Description>
			{#if choice.presets.length}
				<RadioGroup.Root
					value={preset}
					onValueChange={choose}
					disabled={pending}
					aria-label="Preset"
					class="grid gap-3 sm:grid-cols-2"
				>
					{#each choice.presets as item (item.id)}
						<label
							for={`identity-${item.id}`}
							class="flex cursor-pointer items-center gap-3 rounded-xl border bg-card px-4 py-3.5 transition-colors hover:bg-accent has-disabled:cursor-default has-disabled:opacity-60 has-data-[state=checked]:border-primary has-data-[state=checked]:bg-primary/5"
						>
							<RadioGroup.Item id={`identity-${item.id}`} value={item.id} />
							<span class="min-w-0 flex-1 text-sm font-medium">{item.name}</span>
						</label>
					{/each}
				</RadioGroup.Root>
			{:else if !choice.warning}
				<p class="text-sm text-muted-foreground">There is no preset to turn on yet.</p>
			{/if}
			{#if chosen}
				<div class="panel divide-y">
					{#if chosen.modes}
						<div class="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 px-4 py-3.5">
							<p class="text-sm font-medium">Mode</p>
							<SegmentedControl
								label="Mode"
								options={modeChoices}
								value={mode}
								onChange={(value) => (mode = value)}
								disabled={pending}
							/>
						</div>
					{/if}
					<div class="flex items-center justify-between gap-6 px-4 py-3.5">
						<div class="flex min-w-0 flex-col">
							<label for="identity-auto-update" class="text-sm font-medium">
								Update automatically
							</label>
							<p class="text-sm text-muted-foreground">
								When this preset gets newer settings, such as a newer model, identities take them by
								themselves, at start and once a day.
							</p>
						</div>
						<Switch id="identity-auto-update" bind:checked={autoUpdate} disabled={pending} />
					</div>
				</div>
			{/if}
		</Field.Set>
		{#if chosen?.cameras}
			{#if choice.cameras.length}
				<CameraSelection cameras={choice.cameras} bind:watched disabled={pending} />
			{:else}
				<Alert.Root>
					<Alert.Title>Add a camera first</Alert.Title>
					<Alert.Description>
						A detector watches cameras you have connected.

						<Button href={resolve('streams/add')} variant="outline" size="sm" class="mt-2">
							<Plus data-icon="inline-start" aria-hidden="true" />Add cameras
						</Button>
					</Alert.Description>
				</Alert.Root>
			{/if}
		{/if}
		{#if error}
			<p role="alert" class="text-sm text-danger-foreground">{error}</p>
		{/if}
		<div class="flex flex-wrap gap-3">
			<Button
				type="submit"
				disabled={pending || !chosen || (chosen.cameras && !Object.keys(watched).length)}
			>
				{pending ? 'Saving…' : 'Save'}
			</Button>

			<Button variant="outline" href={back.href} disabled={pending}>Cancel</Button>
		</div>
		{#if kind?.followed}
			<ConfirmRemove
				trigger="Turn identities off…"
				title="Turn identities off?"
				description="Individuals are no longer followed or named. The names and pictures you have, and the connection to an identity provider, are kept."
				keep="Keep identities on"
				confirm="Turn off"
				disabled={pending}
				onConfirm={() => save(() => turnOffIdentity(kind.id))}
			/>
		{/if}
	</form>
</section>
