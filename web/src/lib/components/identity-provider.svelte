<script lang="ts">
	import { onMount } from 'svelte';
	import { Check, LoaderCircle, Plug, Plus, Search } from '@lucide/svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import { Input } from '#lib/components/ui/input/index.ts';
	import * as Dialog from '#lib/components/ui/dialog/index.ts';
	import * as Field from '#lib/components/ui/field/index.ts';
	import * as RadioGroup from '#lib/components/ui/radio-group/index.ts';
	import SecretInput from '#lib/components/secret-input.svelte';
	import { plural, recentMoment } from '#lib/format.ts';
	import { AGRIGATE_ADDRESS, type FoundProvider, type ProviderPlace } from '#lib/individuals.ts';
	import { keepFresh } from '#lib/hooks/keep-fresh.ts';
	import { Attempt } from '#lib/hooks/attempt.svelte.ts';
	import { refresh } from '#lib/remote-calls.ts';
	import {
		findIdentityProviders,
		getIdentityProvider,
		saveIdentityProvider,
		savePlace
	} from '#lib/remote/identities.remote.ts';
	import PlaceExit from './place-exit.svelte';

	// An identity provider knows who is at a place, as a milking robot knows who it milks. Agrigate
	// is one, and a place marked in a camera's picture ties what it says to the individual the
	// camera sees leave.
	type Camera = { id: string; name: string };
	let {
		cameras,
		searching = false
	}: {
		cameras: Camera[];
		/** Look for one right away when none is connected, as setup does. */
		searching?: boolean;
	} = $props();
	const saved = $derived(await getIdentityProvider());
	let editing = $state(false);
	let url = $state('');
	let token = $state('');
	const saving = new Attempt();
	let marking = $state<{ place: ProviderPlace; camera: Camera }>();
	// Agrigate on this computer or its network; undefined while it is looked for.
	let found = $state<FoundProvider[]>();
	/** The only one there is: that is the one meant. */
	const only = $derived(!saved && found?.length === 1 ? found[0] : undefined);
	/** Whether there may be no Agrigate yet: none connected, and none found when it was looked for. */
	const missing = $derived(!saved && (found ? !found.length : !searching));
	const host = $derived.by(() => {
		try {
			return new URL((saved ?? only)?.url ?? '').host;
		} catch {
			return '';
		}
	});

	// Who a place identified last changes all the time, so it is asked again while the page shows.
	keepFresh(5, () => (editing || marking || saving.pending ? [] : [getIdentityProvider()]));

	onMount(() => {
		if (searching && !saved) void search();
	});

	function edit() {
		url = saved?.url ?? AGRIGATE_ADDRESS;
		token = saved?.token ?? '';
		saving.error = '';
		editing = true;
		void search();
	}
	async function search() {
		found = undefined;
		try {
			found = await findIdentityProviders();
		} catch {
			found = [];
		}
		// One found, none set yet and no address typed meanwhile: that is the one meant.
		if (!saved && url === AGRIGATE_ADDRESS && found.length === 1) url = found[0].url;
	}
	async function change(save: () => Promise<unknown>) {
		await saving.run(async () => {
			await save();
			await refresh(getIdentityProvider());
			editing = false;
		}, 'Could not save settings.');
		marking = undefined;
	}
</script>

{#snippet download()}
	{#if missing}
		<p class="text-sm text-muted-foreground">
			No Agrigate yet? <a
				href="https://github.com/ESchouten/agrigate/releases/latest"
				target="_blank"
				rel="noreferrer"
				class="underline underline-offset-4"
			>
				Download it here
			</a>.
		</p>
	{/if}
{/snippet}

<section class="flex flex-col gap-3" aria-labelledby="identity-providers">
	<div class="flex flex-col gap-1">
		<h2 id="identity-providers" class="text-base font-semibold">Identity providers</h2>
		<p class="text-sm leading-relaxed text-muted-foreground">
			An identity provider knows who is at a place, such as a milking robot or a feeding station.
			Connect one, then choose which camera sees each place and mark its exit or let it be found
			automatically. An individual that leaves the place then gets the name it gave, and pictures of
			it are saved under that name.
		</p>
	</div>
	<div class="panel flex flex-col gap-4 p-4">
		{#if editing}
			<form
				class="flex flex-col gap-4"
				onsubmit={(event) => {
					event.preventDefault();
					void change(() => saveIdentityProvider({ url, token }));
				}}
			>
				<div class="flex flex-col gap-3">
					<div class="flex flex-wrap items-center justify-between gap-3">
						<h3 id="agrigate-found" class="text-sm font-medium">Agrigate on your network</h3>
						<Button
							variant="outline"
							size="sm"
							disabled={!found || saving.pending}
							onclick={search}
						>
							{#if !found}
								<LoaderCircle data-icon="inline-start" class="animate-spin" aria-hidden="true" />
							{:else}
								<Search data-icon="inline-start" aria-hidden="true" />
							{/if}
							{found ? 'Search again' : 'Searching…'}
						</Button>
					</div>
					{#if found?.length}
						<RadioGroup.Root
							value={url}
							aria-labelledby="agrigate-found"
							class="-mx-2 gap-0"
							disabled={saving.pending}
							onValueChange={(value) => (url = value)}
						>
							{#each found as service, index (service.url)}
								{const host = $derived(new URL(service.url).hostname)}
								<label
									for={`agrigate-choice-${index}`}
									class="flex cursor-pointer items-center gap-3 rounded-lg px-2 py-2.5 hover:bg-accent"
								>
									<RadioGroup.Item id={`agrigate-choice-${index}`} value={service.url} />
									<span class="flex min-w-0 flex-col">
										<span class="text-sm font-medium break-all">
											{host === 'localhost' ? 'This computer' : host}
										</span>
										{#if service.token}
											<span class="text-xs text-muted-foreground">Asks for its token.</span>
										{/if}
									</span>
								</label>
							{/each}
						</RadioGroup.Root>
					{:else if found}
						<p role="status" class="text-sm text-muted-foreground">
							No Agrigate found on this computer or its network. Enter its address below.
						</p>
						{@render download()}
					{/if}
				</div>
				<Field.Field>
					<Field.Label for="agrigate-url">Agrigate address</Field.Label>
					<Input id="agrigate-url" type="url" bind:value={url} disabled={saving.pending} required />
					<Field.Description>
						Agrigate has to run on this computer or on one in the same network.
					</Field.Description>
				</Field.Field>
				<Field.Field>
					<Field.Label for="agrigate-token">Agrigate token</Field.Label>
					<SecretInput
						id="agrigate-token"
						name="token"
						bind:value={token}
						disabled={saving.pending}
					/>
					<Field.Description>Leave empty when Agrigate runs on this computer.</Field.Description>
				</Field.Field>
				<div class="flex flex-wrap gap-3">
					<Button type="submit" disabled={saving.pending || !url.trim()}>
						{saving.pending ? 'Saving…' : 'Save'}
					</Button>
					<Button variant="outline" disabled={saving.pending} onclick={() => (editing = false)}>
						Cancel
					</Button>
				</div>
			</form>
		{:else}
			<div class="flex flex-wrap items-center gap-x-4 gap-y-3">
				<span
					class="flex size-9 shrink-0 items-center justify-center rounded-lg bg-secondary text-secondary-foreground"
				>
					<Plug class="size-[1.125rem]" aria-hidden="true" />
				</span>
				<div class="flex min-w-0 flex-1 basis-48 flex-col">
					{#if !saved}
						<p class="text-sm font-medium">Agrigate</p>
						<p role="status" class="text-sm text-muted-foreground">
							{#if only}
								Found at {host}.
							{:else if searching && !found}
								Searching…
							{:else}
								Not connected.
							{/if}
						</p>
						{@render download()}
					{:else}
						<p class="text-sm font-medium break-words">Agrigate at {host}</p>
						{#if saved.problem === 'token'}
							<p class="text-sm text-danger-foreground">Agrigate does not accept the token.</p>
						{:else if saved.problem}
							<p class="text-sm text-danger-foreground">
								Agrigate does not answer. Check that it is running and that the address is right.
							</p>
						{:else}
							<p class="text-sm text-muted-foreground">Agrigate answers.</p>
						{/if}
					{/if}
				</div>
				<div class="flex flex-wrap gap-2">
					{#if only && !only.token}
						<Button
							size="sm"
							disabled={saving.pending}
							onclick={() => change(() => saveIdentityProvider({ url: only.url, token: '' }))}
						>
							{saving.pending ? 'Connecting…' : 'Connect'}
						</Button>
					{:else}
						<Button variant="outline" size="sm" disabled={saving.pending} onclick={edit}>
							{saved ? 'Change' : 'Set up'}
						</Button>
					{/if}
					{#if saved}
						<Button
							variant="ghost"
							size="sm"
							disabled={saving.pending}
							onclick={() => change(() => saveIdentityProvider(null))}
						>
							Turn off
						</Button>
					{/if}
				</div>
			</div>
			{#if saved?.connections.length}
				<!-- A password changed there stops the names as well. -->
				<div class="flex flex-col gap-3 border-t pt-3">
					<h3 id="agrigate-reads" class="text-sm text-muted-foreground">What Agrigate reads</h3>
					<ul class="flex flex-col gap-3" aria-labelledby="agrigate-reads">
						{#each saved.connections as { id, name, online, problem, said } (id)}
							<li class="flex min-w-0 flex-col text-sm">
								<p class="font-medium break-words">{name}</p>
								<p class={problem ? 'text-danger-foreground' : 'text-muted-foreground'}>
									{#if problem === 'login'}
										The login is not accepted. Change it in Agrigate.
									{:else if problem === 'unreachable'}
										Does not answer.
									{:else if problem}
										Answers, but Agrigate cannot read everything.
									{:else if online}
										Works.
									{:else}
										Agrigate is connecting.
									{/if}
								</p>
								{#if problem && said}
									<p class="text-xs break-words text-muted-foreground">{said}</p>
								{/if}
							</li>
						{/each}
					</ul>
				</div>
			{/if}
			{#if saved?.places.length}
				<ul class="flex flex-col divide-y border-t">
					{#each saved.places as place (place.name)}
						<li
							class="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 pt-3 pb-3 last:pb-0"
						>
							<div class="flex min-w-0 flex-col">
								<p class="text-sm font-medium break-words">
									{place.name}
									<span class="font-normal text-muted-foreground">{place.kind}</span>
								</p>
								<!-- Two places can be one robot, read in two ways that need not agree. -->
								{#if place.program}
									<p class="text-sm text-muted-foreground">Read from {place.program}.</p>
								{/if}
								{#if place.kind === null && !saved.problem}
									<p class="text-sm text-muted-foreground">Agrigate no longer knows this place.</p>
								{:else if !cameras.some(({ id }) => id in place.cameras)}
									<p class="text-sm text-muted-foreground">
										Not used yet. Choose the camera that sees individuals come out of it.
									</p>
								{/if}
								{#each cameras.filter(({ id }) => id in place.cameras) as camera (camera.id)}
									{const { exit, marked, counted, tally } = $derived(place.cameras[camera.id])}
									<p class="text-sm text-muted-foreground">
										{#if marked}
											{camera.name}: marked by you
										{:else if exit}
											{camera.name}: found automatically
										{:else}
											{camera.name}: looking, {plural(counted, ['# let-out', '# let-outs'])} so far
										{/if}
									</p>
									{#if exit && tally?.left}
										<p class="text-sm text-muted-foreground">
											Named on {camera.name}: {tally.named} of the last {tally.left} that left.
										</p>
										<!-- Far fewer names than individuals says the place is marked at the wrong spot. -->
										{#if tally.left >= 10 && tally.named / tally.left < 0.3}
											<p class="text-sm text-danger-foreground">
												Few names on {camera.name}. The camera or exit point may have moved.
											</p>
										{/if}
									{/if}
								{/each}
								<!-- What the place last said, so a person sees that it speaks. -->
								{#if place.kind !== null && !place.connected}
									<p class="text-sm text-danger-foreground">Agrigate does not hear from it now.</p>
								{:else if place.last}
									<p class="text-sm text-muted-foreground">
										Last identified {place.last.name}, {recentMoment(place.last.at)}
									</p>
								{:else if place.kind !== null}
									<p class="text-sm text-muted-foreground">Has identified nobody yet.</p>
								{/if}
							</div>
							<div class="flex flex-wrap gap-2">
								{#each cameras as camera (camera.id)}
									{const enabled = $derived(camera.id in place.cameras)}
									<Button
										variant={enabled ? 'secondary' : 'outline'}
										size="sm"
										disabled={saving.pending}
										onclick={() => (marking = { place, camera })}
									>
										{#if enabled}
											<Check data-icon="inline-start" aria-hidden="true" />
										{:else}
											<Plus data-icon="inline-start" aria-hidden="true" />
										{/if}
										{camera.name}
									</Button>
								{/each}
							</div>
						</li>
					{/each}
				</ul>
			{:else if saved && !saved.problem}
				<p class="text-sm text-muted-foreground">Agrigate knows no place yet.</p>
			{/if}
		{/if}
		{#if saving.error}
			<p role="alert" class="text-sm text-danger-foreground">{saving.error}</p>
		{/if}
	</div>
</section>

<Dialog.Root
	open={!!marking}
	onOpenChange={(open) => {
		if (!open) marking = undefined;
	}}
>
	<Dialog.Content class="max-h-[90dvh] overflow-y-auto sm:max-w-3xl">
		{#if marking}
			{const { place, camera } = $derived(marking)}
			<PlaceExit
				{camera}
				{place}
				saving={saving.pending}
				onDone={(exit) => change(() => savePlace({ camera: camera.id, place: place.name, exit }))}
			/>
		{/if}
	</Dialog.Content>
</Dialog.Root>
