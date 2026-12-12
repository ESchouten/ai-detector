<script lang="ts">
	import { onMount } from 'svelte';
	import { enhance } from '$app/forms';
	import { invalidate, invalidateAll } from '$app/navigation';
	import { resolve } from '$app/paths';
	import { ScanFace, Settings2, X } from '@lucide/svelte';
	import * as Alert from '$lib/components/ui/alert';
	import { Button } from '$lib/components/ui/button';
	import * as Dialog from '$lib/components/ui/dialog';
	import * as Empty from '$lib/components/ui/empty';
	import { Input } from '$lib/components/ui/input';
	import CameraPicture from '$lib/components/camera-picture.svelte';
	import ConfirmRemove from '$lib/components/confirm-remove.svelte';
	import FilterChips from '$lib/components/filter-chips.svelte';
	import PageHeader from '$lib/components/page-header.svelte';
	import Pill from '$lib/components/pill.svelte';
	import { plural, recentMoment } from '$lib/format';
	import {
		canonicalName,
		DAYS_WANTED,
		isSeenFresh,
		namingNotice,
		placeCameraMode
	} from '$lib/individuals';
	import { errorMessage } from '$lib/remote-calls';
	import type { Identity } from '$lib/live-preview';
	import LiveNaming from '$lib/components/live-naming.svelte';
	import {
		getIdentitiesFollowed,
		getIdentitiesRecognised,
		getIdentityNames,
		getIdentityPlaces,
		getIdentityPresets,
		getIdentityProvider,
		getSeenAcross,
		removeIdentity,
		renameIdentity
	} from '$lib/remote/identities.remote';
	import IdentityProvider from './identity-provider.svelte';
	import SightingPicture from '$lib/components/sighting-picture.svelte';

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
	let now = $state(Date.now());
	let search = $state('');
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
	const filteredNamed = $derived.by(() => {
		const query = search.trim().toLowerCase();
		if (!query) return overview.named;
		return overview.named.filter((identity) => identity.name.toLowerCase().includes(query));
	});
	let removing = $state(false);
	let failure = $state('');
	let renaming = $state<string | null>(null);
	let renameTo = $state('');
	let savingRename = $state(false);
	let renameFailure = $state('');
	const otherNames = $derived(
		overview.named.map((identity) => identity.name).filter((name) => name !== renaming)
	);
	const mergeTarget = $derived.by(() => {
		const trimmed = renameTo.trim();
		if (!renaming || !trimmed) return null;
		const matched = canonicalName(trimmed, otherNames);
		return otherNames.includes(matched) ? matched : null;
	});

	function openRename(name: string) {
		renaming = name;
		renameTo = name;
		renameFailure = '';
	}

	async function submitRename() {
		if (!renaming) return;
		savingRename = true;
		renameFailure = '';
		try {
			await renameIdentity({ from: renaming, to: renameTo });
			renaming = null;
			await getIdentityNames()
				.refresh()
				.catch(() => undefined);
			await invalidateAll();
		} catch (cause) {
			renameFailure = errorMessage(cause, 'Could not rename the identity. Try again.');
		} finally {
			savingRename = false;
		}
	}

	function refreshSeenAfter() {
		return async ({ update }: { update: () => Promise<void> }) => {
			await update();
			await getSeenAcross()
				.refresh()
				.catch(() => undefined);
		};
	}

	async function remove(name: string | null) {
		removing = true;
		failure = '';
		try {
			await removeIdentity(name);
			await getIdentityNames()
				.refresh()
				.catch(() => undefined);
			await invalidateAll();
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

	<datalist id="identity-names">
		{#each otherNames as item (item)}
			<option value={item}></option>
		{/each}
	</datalist>

	{#if on && seenAcross.cameras.length}
		<section class="flex flex-col gap-3" aria-labelledby="identities-across">
			<h2 id="identities-across" class="text-base font-semibold">Across cameras</h2>
			<ul class="panel divide-y">
				{#each seenAcross.cameras as entry (entry.id)}
					{@const fresh = isSeenFresh(entry.updated, now)}
					<li class="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 px-4 py-3">
						<button
							type="button"
							class="text-left text-sm font-medium hover:underline"
							onclick={() => (cameraId = entry.id)}
						>
							{entry.label}
						</button>
						<div class="flex flex-wrap items-center justify-end gap-1.5">
							{#if !entry.updated}
								<span class="text-sm text-muted-foreground">Waiting for pictures</span>
							{:else if !fresh}
								<span class="text-sm text-muted-foreground">
									Last updated {recentMoment(entry.updated)}
								</span>
							{:else}
								{#each entry.individuals as individual (individual.name)}
									<Pill tone="neutral">{individual.name}</Pill>
								{/each}
								{#if entry.unnamed > 0}
									<span class="text-xs text-muted-foreground">
										{entry.individuals.length ? '+' : ''}{plural(entry.unnamed, [
											'# unnamed',
											'# unnamed'
										])}
									</span>
								{:else if !entry.individuals.length}
									<span class="text-sm text-muted-foreground">None seen</span>
								{/if}
							{/if}
						</div>
					</li>
				{/each}
			</ul>
		</section>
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
		<section class="flex flex-col gap-3" aria-labelledby="identities-suspects">
			<div class="flex flex-col gap-1">
				<h2 id="identities-suspects" class="text-base font-semibold">Check these names</h2>
				<p class="text-sm text-muted-foreground">
					These automatic names look like another individual.
				</p>
			</div>
			<ul class="flex flex-col gap-3">
				{#each seenAcross.suspects as suspect (suspect.sighting.id)}
					<li class="panel flex flex-col gap-3 p-4">
						<div class="flex flex-wrap items-start gap-3">
							<div class="flex flex-col gap-1">
								<div class="relative size-24 overflow-hidden rounded-lg bg-media">
									<SightingPicture sighting={suspect.sighting} loading="lazy" />
								</div>
								<span class="text-xs text-muted-foreground">{suspect.given}</span>
							</div>
							{#if suspect.reference}
								<div class="flex flex-col gap-1">
									<div class="relative size-24 overflow-hidden rounded-lg bg-media">
										<SightingPicture sighting={suspect.reference} loading="lazy" />
									</div>
									<span class="text-xs text-muted-foreground">{suspect.suggested}</span>
								</div>
							{/if}
							<div class="flex min-w-0 flex-1 basis-48 flex-col gap-1">
								<p class="text-sm font-medium">
									Named {suspect.given} automatically, looks like {suspect.suggested}.
								</p>
								<p class="text-xs text-muted-foreground">
									{recentMoment(suspect.sighting.seen)}
									{#if suspect.quarantined}
										· Held out of matching until checked.
									{/if}
								</p>
							</div>
						</div>
						<div class="flex flex-wrap gap-2">
							<form method="POST" action="?/name" use:enhance={refreshSeenAfter}>
								<input type="hidden" name="sighting" value={suspect.sighting.id} />
								<input type="hidden" name="name" value={suspect.suggested} />
								<Button type="submit" size="sm">Change to {suspect.suggested}</Button>
							</form>
							<form method="POST" action="?/name" use:enhance={refreshSeenAfter}>
								<input type="hidden" name="sighting" value={suspect.sighting.id} />
								<input type="hidden" name="name" value={suspect.given} />
								<Button type="submit" variant="outline" size="sm">Keep as {suspect.given}</Button>
							</form>
							<form method="POST" action="?/unname" use:enhance={refreshSeenAfter}>
								<input type="hidden" name="sighting" value={suspect.sighting.id} />
								<Button type="submit" variant="ghost" size="sm">Remove name</Button>
							</form>
						</div>
					</li>
				{/each}
			</ul>
		</section>
	{/if}

	<!-- Off and never used, the page is only the invitation above. -->
	{#if on || overview.named.length}
		<section class="flex flex-col gap-3" aria-labelledby="identities-named">
			<h2 id="identities-named" class="text-base font-semibold">Named identities</h2>
			{#if overview.named.length}
				{#if overview.named.length >= 6}
					<Input
						type="search"
						bind:value={search}
						placeholder="Find by name or number"
						aria-label="Find by name or number"
					/>
				{/if}
				{#if filteredNamed.length}
					<ul class="panel divide-y">
						{#each filteredNamed as identity (identity.name)}
							{@const activeCamera = activeByName[identity.name]}
							{@const last = seenAcross.last[identity.name]}
							<li>
								<details class="group">
									<summary
										class="flex cursor-pointer list-none items-center justify-between gap-4 px-4 py-3.5"
									>
										<span class="flex flex-wrap items-center gap-2 text-sm font-medium">
											<span>{identity.name}</span>
											{#if activeCamera}
												<Pill tone="ok">On {activeCamera} now</Pill>
											{/if}
										</span>
										<span class="flex flex-wrap justify-end gap-x-1 text-sm text-muted-foreground">
											{#if !activeCamera && last}
												<span>{last.cameraLabel}, {recentMoment(last.seen)}</span>
												<span>·</span>
											{/if}
											<span>{plural(identity.ids.length, ['# sighting', '# sightings'])}</span>
											<span>·</span>
											<span>{plural(identity.days, ['# day', '# days'])}</span>
										</span>
									</summary>
									<ul class="flex flex-wrap gap-2 px-4 pb-4">
										{#each identity.shown as sighting (sighting.id)}
											<li class="relative size-24 overflow-hidden rounded-lg bg-media">
												<SightingPicture {sighting} loading="lazy" />
												<form
													method="POST"
													action="?/unname"
													use:enhance
													class="absolute top-1 right-1"
												>
													<input type="hidden" name="sighting" value={sighting.id} />
													<button
														type="submit"
														aria-label={`Not ${identity.name}: remove the name from this picture`}
														class="flex size-7 items-center justify-center rounded-full bg-black/65 text-white outline-none hover:bg-black/80 focus-visible:ring-[3px] focus-visible:ring-ring/60"
													>
														<X class="size-4" aria-hidden="true" />
													</button>
												</form>
											</li>
										{/each}
									</ul>
									<div class="flex flex-wrap gap-2 px-4 pb-4">
										<Button
											variant="outline"
											size="sm"
											href={resolve(`/detections?individual=${encodeURIComponent(identity.name)}`)}
										>
											Recordings
										</Button>
										{#if !identity.provided}
											<Button
												type="button"
												variant="outline"
												size="sm"
												disabled={removing}
												onclick={() => openRename(identity.name)}
											>
												Rename…
											</Button>
										{/if}
										<ConfirmRemove
											trigger="Delete…"
											title={`Delete ${identity.name}?`}
											description="Its name and all its pictures are deleted for good. When it is named again, by you or an identity provider, it starts anew."
											keep="Keep"
											confirm="Delete"
											disabled={removing}
											onConfirm={() => remove(identity.name)}
										/>
									</div>
								</details>
							</li>
						{/each}
					</ul>
				{:else}
					<p class="text-sm text-muted-foreground">No matching identities.</p>
				{/if}
				<ConfirmRemove
					trigger="Delete all identities…"
					title="Delete all identities?"
					description="Every name and all pictures kept under the names are deleted for good. Whoever is named again, by you or an identity provider, starts anew."
					keep="Keep"
					confirm="Delete all"
					disabled={removing}
					onConfirm={() => remove(null)}
				/>
			{:else}
				<p class="text-sm text-muted-foreground">No identities named yet.</p>
			{/if}
		</section>
	{/if}

	{#if on && places}<IdentityProvider cameras={data.cameras} />{/if}
</section>

<Dialog.Root
	open={renaming !== null}
	onOpenChange={(open) => {
		if (!open) renaming = null;
	}}
>
	<Dialog.Content class="sm:max-w-md">
		{#if renaming}
			<Dialog.Header>
				<Dialog.Title>Rename {renaming}</Dialog.Title>
				<Dialog.Description>
					{#if mergeTarget}
						Both become one identity with all their pictures. Recordings made before keep the old
						name.
					{:else}
						Recordings made before keep the old name.
					{/if}
				</Dialog.Description>
			</Dialog.Header>
			<form
				class="flex flex-col gap-3"
				onsubmit={(event) => {
					event.preventDefault();
					void submitRename();
				}}
			>
				<label for="rename-identity" class="text-sm font-medium">Name or number</label>
				<div class="flex flex-wrap gap-2">
					<Input
						id="rename-identity"
						bind:value={renameTo}
						list="identity-names"
						maxlength={40}
						autocomplete="off"
						required
						class="max-w-48"
					/>
					<Button type="submit" disabled={savingRename}>
						{#if savingRename}
							Saving…
						{:else if mergeTarget}
							Merge with {mergeTarget}
						{:else}
							Rename
						{/if}
					</Button>
				</div>
				{#if renameFailure}
					<p role="alert" class="text-sm text-danger-foreground">{renameFailure}</p>
				{/if}
			</form>
		{/if}
	</Dialog.Content>
</Dialog.Root>
