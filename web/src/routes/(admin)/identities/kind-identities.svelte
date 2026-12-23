<script lang="ts">
	import { onMount } from 'svelte';
	import { ScanFace } from '@lucide/svelte';
	import type { LiveIdentity } from '#lib/generated/contract.ts';
	import * as Alert from '#lib/components/ui/alert/index.ts';
	import CameraPicture from '#lib/components/camera-picture.svelte';
	import FilterChips from '#lib/components/filter-chips.svelte';
	import LiveNaming from '#lib/components/live-naming.svelte';
	import { plural } from '#lib/format.ts';
	import { DAYS_WANTED, suggestsOnly, type IndividualKind } from '#lib/individuals.ts';
	import { errorMessage, refresh } from '#lib/remote-calls.ts';
	import {
		getIdentityOverview,
		getIdentityPresets,
		getIdentityProvider,
		getSeenAcross
	} from '#lib/remote/identities.remote.ts';
	import IdentityProvider from './identity-provider.svelte';
	import NameReaders from './name-readers.svelte';
	import NamedIdentities from './named-identities.svelte';
	import SuspectNames from './suspect-names.svelte';

	// What is kept of one kind of individual, and how naming them goes.
	let { kind }: { kind: IndividualKind } = $props();
	const [provider, choice, overview, seen] = $derived(
		await Promise.all([
			kind.places ? getIdentityProvider() : null,
			getIdentityPresets(),
			getIdentityOverview(kind.id),
			getSeenAcross(kind.id)
		])
	);
	// Sightings and names come while the page shows.
	onMount(() => {
		const every = (seconds: number, query: typeof getSeenAcross | typeof getIdentityOverview) =>
			setInterval(() => {
				if (!document.hidden)
					void query(kind.id)
						.refresh()
						.catch(() => undefined);
			}, seconds * 1000);
		const timers = [every(5, getSeenAcross), every(15, getIdentityOverview)];
		return () => timers.forEach(clearInterval);
	});

	let cameraId = $state<string>();
	const camera = $derived(seen.cameras.find(({ id }) => id === cameraId) ?? seen.cameras.at(0));
	let naming = $state<LiveIdentity | null>(null);

	const preset = $derived(
		choice.presets.find(({ kind: own, followed }) => own === kind.id && followed)
	);
	const mode = $derived(preset?.modes?.find(({ id }) => id === preset.followed?.mode));
	const watching = $derived(
		choice.cameras.filter(({ id }) => id in (preset?.followed?.watched ?? {}))
	);
	const unnamed = $derived(!provider && !overview.named.length);
	const providerUnused = $derived(
		!!seen.cameras.length &&
			!!provider?.places.length &&
			!provider.places.some(({ cameras }) => seen.cameras.some(({ id }) => id in cameras))
	);
	// Without a model nothing recognises them, however often they are named.
	const waiting = $derived(kind.recognised ? suggestsOnly(overview, seen) : null);
	// Names to list at most; an installation can have hundreds.
	const LISTED = 12;
	const few = $derived(
		overview.named.filter(({ days }) => days < DAYS_WANTED).map(({ name }) => name)
	);

	let saving = $state(false);
	let failure = $state('');
	/** Saves a change to the names and shows them as they are then. */
	async function change(save: () => Promise<unknown>) {
		saving = true;
		failure = '';
		try {
			await save();
			await refresh(getIdentityOverview(kind.id), getSeenAcross(kind.id));
		} catch (cause) {
			failure = errorMessage(cause, 'Could not save the change. Try again.');
		} finally {
			saving = false;
		}
	}
</script>

{#if kind.followed}
	<!-- What is on, as a detector's card says what it watches. -->
	<div class="panel flex flex-col gap-3 p-4">
		<div class="flex items-center gap-4">
			<span
				class="flex size-9 shrink-0 items-center justify-center rounded-lg bg-secondary text-secondary-foreground"
			>
				<ScanFace class="size-[1.125rem]" aria-hidden="true" />
			</span>
			<div class="flex min-w-0 flex-col">
				{#if preset}
					<p class="text-sm font-medium break-words">
						{preset.name}
						{#if mode}
							<span class="font-normal text-muted-foreground">{mode.name}</span>
						{/if}
					</p>
					<p class="text-sm text-muted-foreground">
						{#if watching.length}
							Followed on {watching.map(({ name }) => name).join(', ')}
						{:else if preset.followed?.autoUpdate}
							On. Newer settings of this preset are taken by themselves.
						{:else}
							On. Newer settings of this preset are not taken.
						{/if}
					</p>
				{:else}
					<p class="text-sm font-medium">Own settings</p>
					<p class="text-sm text-muted-foreground">On, as set in config.json.</p>
				{/if}
			</div>
		</div>
		{#if !kind.recognised}
			<p class="text-sm text-muted-foreground">
				No model recognises them yet. One has the name it is given for as long as a camera follows
				it, and its pictures are kept under that name.
			</p>
		{/if}
		{#if choice.warning}
			<p role="alert" class="text-sm text-danger-foreground">{choice.warning}</p>
		{/if}
	</div>
{/if}

{#if kind.followed && (!seen.cameras.length || unnamed || provider?.problem || providerUnused)}
	<Alert.Root>
		<Alert.Title>Still to do</Alert.Title>
		<Alert.Description>
			<ul class="flex list-disc flex-col gap-1 pl-4">
				{#if !seen.cameras.length}
					<li>No camera follows them yet.</li>
				{/if}
				{#if unnamed}
					<li>
						{#if kind.places}
							Nobody has a name yet. Connect an identity provider below, or tap one in the live
							picture.
						{:else}
							Nobody has a name yet. Tap one in the live picture.
						{/if}
					</li>
				{:else if provider?.problem}
					<li>The identity provider does not answer, so its places name nobody.</li>
				{:else if providerUnused}
					<li>
						No place of the identity provider is on a camera yet. Choose a camera for each place
						below.
					</li>
				{/if}
			</ul>
		</Alert.Description>
	</Alert.Root>
{/if}

{#if failure}
	<Alert.Root variant="destructive">
		<Alert.Description>{failure}</Alert.Description>
	</Alert.Root>
{/if}
{#if waiting}
	<Alert.Root>
		<Alert.Title>Automatic naming is waiting</Alert.Title>
		<Alert.Description>
			{#if waiting === 'night'}
				At night, alerts only suggest names for now. Naming some at night helps.
			{:else if waiting === 'day'}
				By day, alerts only suggest names for now. Naming some in daylight helps.
			{:else}
				Alerts only suggest names for now. The named pictures do not yet tell the identities apart
				surely enough. Name more of them on other days.
			{/if}
		</Alert.Description>
	</Alert.Root>
{:else if kind.recognised && few.length}
	<Alert.Root>
		<Alert.Title>Name these on more days</Alert.Title>
		<Alert.Description>
			<p>
				An identity named on fewer than three days is recognised less often and can get the name of
				one that looks like it. Tap it in the live picture or on a recording.
			</p>
			<p class="flex flex-wrap gap-x-1 font-medium text-foreground">
				<span>{few.slice(0, LISTED).join(', ')}</span>
				{#if few.length > LISTED}
					<span>{plural(few.length - LISTED, ['and # more', 'and # more'])}</span>
				{/if}
			</p>
		</Alert.Description>
	</Alert.Root>
{/if}

{#if camera}
	<section class="flex flex-col gap-3" aria-labelledby="identities-live">
		<h2 id="identities-live" class="text-base font-semibold">On camera now</h2>
		<p class="text-sm text-muted-foreground">
			Tap one in the picture to say who it is. It can be named a few seconds after it appears.
		</p>
		{#if seen.cameras.length > 1}
			<FilterChips
				label="Camera"
				required
				options={seen.cameras.map((item) => ({ value: item.id, label: item.name }))}
				value={camera.id}
				onChange={(value) => (cameraId = value)}
			/>
		{/if}
		{#key camera.id}
			<CameraPicture
				id={camera.id}
				label={camera.name}
				monitored
				ownShape
				onselect={(box) => (naming = box.identity)}
				selected={naming?.sighting}
			/>
		{/key}
	</section>
	<LiveNaming bind:identity={naming} />
{/if}

{#if seen.suspects.length}
	<SuspectNames kind={kind.id} suspects={seen.suspects} named={overview.named} {saving} {change} />
{/if}

<!-- Off and never used, the page is only the invitation above. -->
{#if kind.followed || overview.named.length}
	<NamedIdentities kind={kind.id} named={overview.named} {seen} {saving} {change} />
{/if}

{#if kind.followed}
	{#if kind.places}<IdentityProvider cameras={seen.cameras} />{/if}
	<NameReaders kind={kind.id} cameras={seen.cameras} />
{/if}
