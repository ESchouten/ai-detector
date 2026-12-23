<script lang="ts">
	import { onMount } from 'svelte';
	import { resolve } from '$app/paths';
	import { ScanFace, Settings2 } from '@lucide/svelte';
	import type { LiveIdentity } from '$lib/generated/contract.js';
	import * as Alert from '$lib/components/ui/alert';
	import { Button } from '$lib/components/ui/button';
	import * as Empty from '$lib/components/ui/empty';
	import CameraPicture from '$lib/components/camera-picture.svelte';
	import FilterChips from '$lib/components/filter-chips.svelte';
	import LiveNaming from '$lib/components/live-naming.svelte';
	import PageHeader from '$lib/components/page-header.svelte';
	import { plural } from '$lib/format';
	import { DAYS_WANTED, suggestsOnly } from '$lib/individuals';
	import { errorMessage, refresh } from '$lib/remote-calls';
	import {
		getIdentityOverview,
		getIdentityPresets,
		getIdentityProvider,
		getIdentitySettings,
		getSeenAcross
	} from '$lib/remote/identities.remote';
	import IdentityProvider from './identity-provider.svelte';
	import NameReaders from './name-readers.svelte';
	import NamedIdentities from './named-identities.svelte';
	import SuspectNames from './suspect-names.svelte';

	const [settings, provider, choice, overview, seen] = $derived(
		await Promise.all([
			getIdentitySettings(),
			getIdentityProvider(),
			getIdentityPresets(),
			getIdentityOverview(),
			getSeenAcross()
		])
	);
	// Sightings and names come while the page shows.
	onMount(() => {
		const every = (seconds: number, query: typeof getSeenAcross | typeof getIdentityOverview) =>
			setInterval(() => {
				if (!document.hidden)
					void query()
						.refresh()
						.catch(() => undefined);
			}, seconds * 1000);
		const timers = [every(5, getSeenAcross), every(15, getIdentityOverview)];
		return () => timers.forEach(clearInterval);
	});

	let cameraId = $state<string>();
	const camera = $derived(seen.cameras.find(({ id }) => id === cameraId) ?? seen.cameras.at(0));
	let naming = $state<LiveIdentity | null>(null);

	const setup = resolve('/identities/setup');
	const followed = $derived(choice.presets.find(({ id }) => id === choice.followed?.id));
	const followedMode = $derived(followed?.modes?.find(({ id }) => id === choice.followed?.mode));
	const watching = $derived(choice.cameras.filter(({ source }) => choice.source.includes(source)));
	const unnamed = $derived(!provider && !overview.named.length);
	const providerUnused = $derived(
		!!seen.cameras.length &&
			!!provider?.places.length &&
			!provider.places.some(({ cameras }) => seen.cameras.some(({ id }) => id in cameras))
	);
	// Without a model nothing recognises them, however often they are named.
	const waiting = $derived(settings.recognised ? suggestsOnly(overview, seen) : null);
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
			await refresh(getIdentityOverview(), getSeenAcross());
		} catch (cause) {
			failure = errorMessage(cause, 'Could not save the change. Try again.');
		} finally {
			saving = false;
		}
	}
</script>

<section class="page-narrow">
	<PageHeader
		title="Identities"
		description={settings.recognised
			? 'Give an individual a name or number from the live picture, a recording, or an identity provider; alerts then name the identities they recognise.'
			: 'An individual that a camera follows gets a name or number, from you or from an identity provider, and its pictures are kept under it.'}
	>
		{#snippet actions()}
			{#if settings.followed}
				<Button href={setup} variant="outline">
					<Settings2 data-icon="inline-start" aria-hidden="true" />Change
				</Button>
			{/if}
		{/snippet}
	</PageHeader>

	{#if settings.followed}
		<!-- What is on, as a detector's card says what it watches. -->
		<div class="panel flex flex-col gap-3 p-4">
			<div class="flex items-center gap-4">
				<span
					class="flex size-9 shrink-0 items-center justify-center rounded-lg bg-secondary text-secondary-foreground"
				>
					<ScanFace class="size-[1.125rem]" aria-hidden="true" />
				</span>
				<div class="flex min-w-0 flex-col">
					{#if followed}
						<p class="text-sm font-medium break-words">
							{followed.name}
							{#if followedMode}
								<span class="font-normal text-muted-foreground">{followedMode.name}</span>
							{/if}
						</p>
						<p class="text-sm text-muted-foreground">
							{#if watching.length}
								Followed on {watching.map((camera) => camera.label).join(', ')}
							{:else if choice.autoUpdate}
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
			{#if !settings.recognised}
				<p class="text-sm text-muted-foreground">
					No model recognises them yet. One has the name it is given for as long as a camera follows
					it, and its pictures are kept under that name.
				</p>
			{/if}
			{#if choice.warning}
				<p role="alert" class="text-sm text-danger-foreground">{choice.warning}</p>
			{/if}
		</div>
	{:else}
		<Empty.Root class="border border-dashed">
			<Empty.Header>
				<Empty.Media variant="icon"><ScanFace aria-hidden="true" /></Empty.Media>
				<Empty.Title>Identities are off</Empty.Title>
				<Empty.Description>Nobody is followed or recognised.</Empty.Description>
			</Empty.Header>
			<Empty.Content>
				<Button href={setup}>Turn on identities</Button>
			</Empty.Content>
		</Empty.Root>
	{/if}

	{#if settings.followed && (!seen.cameras.length || unnamed || provider?.problem || providerUnused)}
		<Alert.Root>
			<Alert.Title>Still to do</Alert.Title>
			<Alert.Description>
				<ul class="flex list-disc flex-col gap-1 pl-4">
					{#if !seen.cameras.length}
						<li>No camera follows them yet.</li>
					{/if}
					{#if unnamed}
						<li>
							{#if settings.places}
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
	{:else if settings.recognised && few.length}
		<Alert.Root>
			<Alert.Title>Name these on more days</Alert.Title>
			<Alert.Description>
				<p>
					An identity named on fewer than three days is recognised less often and can get the name
					of one that looks like it. Tap it in the live picture or on a recording.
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
					options={seen.cameras.map((item) => ({ value: item.id, label: item.label }))}
					value={camera.id}
					onChange={(value) => (cameraId = value)}
				/>
			{/if}
			{#key camera.id}
				<CameraPicture
					id={camera.id}
					label={camera.label}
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
		<SuspectNames suspects={seen.suspects} named={overview.named} {saving} {change} />
	{/if}

	<!-- Off and never used, the page is only the invitation above. -->
	{#if settings.followed || overview.named.length}
		<NamedIdentities named={overview.named} {seen} {saving} {change} />
	{/if}

	{#if settings.followed}
		{#if settings.places}<IdentityProvider cameras={seen.cameras} />{/if}
		<NameReaders cameras={seen.cameras} />
	{/if}
</section>
