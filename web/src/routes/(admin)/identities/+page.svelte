<script lang="ts">
	import { onMount } from 'svelte';
	import { invalidate, invalidateAll } from '$app/navigation';
	import { resolve } from '$app/paths';
	import { ScanFace, Settings2 } from '@lucide/svelte';
	import * as Alert from '$lib/components/ui/alert';
	import { Button } from '$lib/components/ui/button';
	import * as Empty from '$lib/components/ui/empty';
	import CameraPicture from '$lib/components/camera-picture.svelte';
	import FilterChips from '$lib/components/filter-chips.svelte';
	import LiveNaming from '$lib/components/live-naming.svelte';
	import PageHeader from '$lib/components/page-header.svelte';
	import { plural } from '$lib/format';
	import { DAYS_WANTED, isSeenFresh, namingNotice, placeCameraMode } from '$lib/individuals';
	import type { Identity } from '$lib/live-preview';
	import { errorMessage } from '$lib/remote-calls';
	import {
		getIdentitiesFollowed,
		getIdentitiesRecognised,
		getIdentityNames,
		getIdentityPlaces,
		getIdentityPresets,
		getIdentityProvider,
		getSeenAcross,
		removeIdentity
	} from '$lib/remote/identities.remote';
	import AcrossCameras from './across-cameras.svelte';
	import IdentityProvider from './identity-provider.svelte';
	import NameReaders from './name-readers.svelte';
	import NamedIdentities from './named-identities.svelte';
	import RenameIdentityDialog from './rename-identity-dialog.svelte';
	import SuspectNames from './suspect-names.svelte';

	let { data, form } = $props();
	const overview = $derived(data.overview);
	// Names to list at most; an installation can have hundreds.
	const LISTED = 12;
	const few = $derived(
		overview.named
			.filter((identity) => identity.days < DAYS_WANTED)
			.map((identity) => identity.name)
	);
	let cameraId = $state<string>();
	const camera = $derived(data.cameras.find((item) => item.id === cameraId) ?? data.cameras.at(0));
	let naming = $state<Identity | null>(null);
	let renaming = $state<string | null>(null);
	let now = $state(Date.now());
	// Sightings and names come while the page shows, so they are read again every so often; not
	// while someone names one, whose field would move or go.
	const REFRESH = 15_000;
	const SEEN_REFRESH = 5_000;
	onMount(() => {
		const timer = setInterval(() => {
			const typing = document.activeElement instanceof HTMLInputElement;
			if (naming || renaming || typing || document.hidden) return;
			void invalidate('app:identities').catch(() => undefined);
		}, REFRESH);
		const seenTimer = setInterval(() => {
			now = Date.now();
			if (document.hidden) return;
			void getSeenAcross()
				.refresh()
				.catch(() => undefined);
		}, SEEN_REFRESH);
		return () => {
			clearInterval(timer);
			clearInterval(seenTimer);
		};
	});
	// Naming on more days helps a model recognise; without one the page does not ask for it.
	const [on, recognised, places, provider, choice, seenAcross] = $derived(
		await Promise.all([
			getIdentitiesFollowed(),
			getIdentitiesRecognised(),
			getIdentityPlaces(),
			getIdentityProvider(),
			getIdentityPresets(),
			getSeenAcross()
		])
	);
	const setup = resolve('/identities/setup');
	const followed = $derived(choice.presets.find(({ id }) => id === choice.followed?.id));
	const followedMode = $derived(followed?.modes?.find(({ id }) => id === choice.followed?.mode));
	const watching = $derived(choice.cameras.filter(({ source }) => choice.source.includes(source)));
	const notice = $derived(
		namingNotice(
			recognised,
			{
				namedCount: overview.named.length,
				namedDays: overview.namedDays,
				hasColour: overview.hasColour
			},
			seenAcross
		)
	);
	const unnamed = $derived(!provider && !overview.named.length);
	const providerUnused = $derived(
		Boolean(
			data.cameras.length &&
			provider &&
			!provider.problem &&
			provider.places.length &&
			!provider.places.some((place) =>
				data.cameras.some((item) => placeCameraMode(place, item.id) !== 'off')
			)
		)
	);
	const activeByName = $derived.by(() => {
		const active: Record<string, string> = {};
		for (const entry of seenAcross.cameras) {
			if (!isSeenFresh(entry.updated, now)) continue;
			for (const individual of entry.individuals)
				if (!(individual.name in active)) active[individual.name] = entry.label;
		}
		return active;
	});
	const allNames = $derived(overview.named.map((identity) => identity.name));
	let removing = $state(false);
	let failure = $state('');

	async function refreshNames() {
		await getIdentityNames()
			.refresh()
			.catch(() => undefined);
		await invalidateAll();
	}

	async function remove(name: string | null) {
		removing = true;
		failure = '';
		try {
			await removeIdentity(name);
			await refreshNames();
		} catch (cause) {
			failure = errorMessage(cause, 'Try again.');
		} finally {
			removing = false;
		}
	}
</script>

<section class="page-narrow">
	<PageHeader
		title="Identities"
		description={recognised
			? 'Give an individual a name or number from the live picture, a recording, or an identity provider; alerts then name the identities they recognise.'
			: 'An individual that a camera follows gets a name or number, from you or from an identity provider, and its pictures are kept under it.'}
	>
		{#snippet actions()}
			{#if on}
				<Button href={setup} variant="outline">
					<Settings2 data-icon="inline-start" aria-hidden="true" />Change
				</Button>
			{/if}
		{/snippet}
	</PageHeader>

	{#if on}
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
			{#if !recognised}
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

	{#if on && (!data.cameras.length || unnamed || provider?.problem || providerUnused)}
		<Alert.Root>
			<Alert.Title>Still to do</Alert.Title>
			<Alert.Description>
				<ul class="flex list-disc flex-col gap-1 pl-4">
					{#if !data.cameras.length}
						<li>No camera follows them yet.</li>
					{/if}
					{#if unnamed}
						<li>
							{#if places}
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

	{#if form?.message}
		<Alert.Root variant="destructive">
			<Alert.Title>Could not save the name</Alert.Title>
			<Alert.Description>{form.message}</Alert.Description>
		</Alert.Root>
	{/if}
	{#if failure}
		<Alert.Root variant="destructive">
			<Alert.Title>Could not delete</Alert.Title>
			<Alert.Description>{failure}</Alert.Description>
		</Alert.Root>
	{/if}
	{#if notice === 'second'}
		<Alert.Root>
			<Alert.Title>Name a second identity</Alert.Title>
			<Alert.Description>
				Alerts only suggest names until at least two identities have names.
			</Alert.Description>
		</Alert.Root>
	{:else if notice === 'more-days'}
		<Alert.Root>
			<Alert.Title>Name sightings from one more day</Alert.Title>
			<Alert.Description>
				Alerts only suggest names until named sightings span at least three hours on the first day
				or two days. From then on they name the identities they are sure of.
			</Alert.Description>
		</Alert.Root>
	{:else if notice === 'waiting'}
		<Alert.Root>
			<Alert.Title>Automatic naming is waiting</Alert.Title>
			<Alert.Description>
				Alerts only suggest names for now. The named pictures do not yet tell the identities apart
				surely enough. Name more of them on other days.
			</Alert.Description>
		</Alert.Root>
	{:else if notice === 'night-waiting'}
		<Alert.Root>
			<Alert.Title>Night naming is waiting</Alert.Title>
			<Alert.Description>
				At night, alerts only suggest names for now. Naming some at night helps.
			</Alert.Description>
		</Alert.Root>
	{:else if notice === 'day-waiting'}
		<Alert.Root>
			<Alert.Title>Day naming is waiting</Alert.Title>
			<Alert.Description>
				By day, alerts only suggest names for now. Naming some in daylight helps.
			</Alert.Description>
		</Alert.Root>
	{:else if recognised && few.length}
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

	{#if on && seenAcross.cameras.length}
		<AcrossCameras cameras={seenAcross.cameras} {now} onSelectCamera={(id) => (cameraId = id)} />
	{/if}

	{#if camera}
		<section class="flex flex-col gap-3" aria-labelledby="identities-live">
			<h2 id="identities-live" class="text-base font-semibold">On camera now</h2>
			<p class="text-sm text-muted-foreground">
				Tap one in the picture to say who it is. It can be named a few seconds after it appears.
			</p>
			{#if data.cameras.length > 1}
				<FilterChips
					label="Camera"
					required
					options={data.cameras.map((item) => ({ value: item.id, label: item.label }))}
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

	{#if seenAcross.suspects.length}
		<SuspectNames suspects={seenAcross.suspects} />
	{/if}

	<!-- Off and never used, the page is only the invitation above. -->
	{#if on || overview.named.length}
		<NamedIdentities
			named={overview.named}
			{activeByName}
			lastSeen={seenAcross.last}
			{removing}
			onRename={(name) => (renaming = name)}
			onRemove={remove}
		/>
	{/if}

	{#if on && places}<IdentityProvider cameras={data.cameras} />{/if}
	{#if on}<NameReaders cameras={data.cameras} />{/if}
</section>

<RenameIdentityDialog
	name={renaming}
	{allNames}
	onClose={() => (renaming = null)}
	onRenamed={refreshNames}
/>
