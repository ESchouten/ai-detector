<script lang="ts">
	import { onMount } from 'svelte';
	import { Plug, SquareDashed } from '@lucide/svelte';
	import * as v from 'valibot';
	import { Button } from '$lib/components/ui/button';
	import { Input } from '$lib/components/ui/input';
	import * as Dialog from '$lib/components/ui/dialog';
	import * as Field from '$lib/components/ui/field';
	import SecretInput from '$lib/components/secret-input.svelte';
	import { plural, recentMoment } from '$lib/format';
	import { AGRIGATE_ADDRESS, providerInput, type ProviderPlace } from '$lib/individuals';
	import { errorMessage, refresh } from '$lib/remote-calls';
	import {
		getIdentityProvider,
		saveIdentityProvider,
		savePlace
	} from '$lib/remote/identities.remote';
	import PlaceExit from './place-exit.svelte';

	// An identity provider knows who is at a place, as a milking robot knows who it milks. Agrigate's
	// farm service is one, and a place marked in a camera's picture ties what it says to the
	// individual the camera sees leave.
	type Camera = { id: string; label: string };
	let { cameras }: { cameras: Camera[] } = $props();
	const saved = $derived(await getIdentityProvider());
	let editing = $state(false);
	let url = $state('');
	let token = $state('');
	let pending = $state(false);
	let error = $state('');
	let marking = $state<{ place: ProviderPlace; camera: Camera }>();
	const host = $derived.by(() => {
		try {
			return new URL(saved?.url ?? '').host;
		} catch {
			return '';
		}
	});

	// Who a place identified last changes all the time, so it is asked again while the page shows.
	const REFRESH = 5000;
	// What Agrigate reads a place through, by its driver, where that is not the robot itself.
	const PROGRAMS: Record<string, string> = {
		t4c: /* @wc-ignore */ 'T4C / Horizon',
		fullsense: 'FULLSENSE'
	};
	onMount(() => {
		const timer = setInterval(() => {
			if (editing || marking || pending || document.hidden) return;
			void getIdentityProvider()
				.refresh()
				.catch(() => undefined);
		}, REFRESH);
		return () => clearInterval(timer);
	});

	function edit() {
		url = saved?.url ?? AGRIGATE_ADDRESS;
		token = saved?.token ?? '';
		error = '';
		editing = true;
	}
	async function change(save: () => Promise<unknown>) {
		pending = true;
		error = '';
		try {
			await save();
			await refresh(getIdentityProvider());
			editing = false;
		} catch (cause) {
			error = errorMessage(cause, 'Could not save settings.');
		} finally {
			pending = false;
			marking = undefined;
		}
	}
	function connect() {
		// Check here as well: the server only answers a rejected request with "Bad Request".
		const checked = v.safeParse(providerInput, { url, token });
		if (checked.success) void change(() => saveIdentityProvider(checked.output));
		else error = checked.issues[0].message;
	}
</script>

<section class="flex flex-col gap-3" aria-labelledby="identity-providers">
	<div class="flex flex-col gap-1">
		<h2 id="identity-providers" class="text-base font-semibold">Identity providers</h2>
		<p class="text-sm leading-relaxed text-muted-foreground">
			An identity provider knows who is at a place, such as a milking robot or a feeding station.
			Connect one. Where an individual comes out of each place is found in the cameras’ pictures by
			itself, or you mark it. An individual that leaves a place then gets the name the place gave
			it, and pictures of it are saved under that name.
		</p>
	</div>
	<div class="panel flex flex-col gap-4 p-4">
		{#if editing}
			<form
				class="flex flex-col gap-4"
				onsubmit={(event) => {
					event.preventDefault();
					connect();
				}}
			>
				<Field.Field>
					<Field.Label for="agrigate-url">Agrigate address</Field.Label>
					<Input id="agrigate-url" type="url" bind:value={url} disabled={pending} required />
					<Field.Description>
						Agrigate has to run on this computer or on one in the same network.
					</Field.Description>
				</Field.Field>
				<Field.Field>
					<Field.Label for="agrigate-token">Agrigate token</Field.Label>
					<SecretInput id="agrigate-token" name="token" bind:value={token} disabled={pending} />
					<Field.Description>Leave empty when Agrigate runs on this computer.</Field.Description>
				</Field.Field>
				<div class="flex flex-wrap gap-3">
					<Button type="submit" disabled={pending || !url.trim()}>
						{pending ? 'Saving…' : 'Save'}
					</Button>
					<Button variant="outline" disabled={pending} onclick={() => (editing = false)}>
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
						<p class="text-sm text-muted-foreground">Not connected.</p>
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
					<Button variant="outline" size="sm" disabled={pending} onclick={edit}>
						{saved ? 'Change' : 'Set up'}
					</Button>
					{#if saved}
						<Button
							variant="ghost"
							size="sm"
							disabled={pending}
							onclick={() => change(() => saveIdentityProvider(null))}
						>
							Turn off
						</Button>
					{/if}
				</div>
			</div>
			{#if saved?.places.length}
				<ul class="flex flex-col divide-y border-t">
					{#each saved.places as place (place.name)}
						{@const marked = cameras.filter(
							(camera) => place.exits[camera.id] ?? place.areas[camera.id]
						)}
						{@const found = cameras.filter((camera) => place.found[camera.id])}
						{@const ignored = cameras.filter((camera) => place.ignored[camera.id])}
						<li
							class="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 pt-3 pb-3 last:pb-0"
						>
							<div class="flex min-w-0 flex-col">
								<p class="text-sm font-medium break-words">
									{place.name}
									<span class="font-normal text-muted-foreground">
										{#if place.kind === 'milkingRobot'}Milking robot{:else if place.kind === 'feedingStation'}Feeding
											station{:else if place.kind === 'gate'}Gate{/if}
									</span>
								</p>
								<!-- Two places can be one robot, read in two ways that need not agree. -->
								{#if place.driver === 'astronaut'}
									<p class="text-sm text-muted-foreground">Read from the robot itself.</p>
								{:else if place.driver}
									<p class="text-sm text-muted-foreground">
										Read from {PROGRAMS[place.driver] ?? place.driver}.
									</p>
								{/if}
								<p class="text-sm text-muted-foreground">
									{#if !place.kind && !saved.problem}
										Agrigate no longer knows this place.
									{:else if marked.length}
										Marked on {marked.map((camera) => camera.label).join(', ')}
									{:else if !found.length && (!cameras.length || ignored.length < cameras.length)}
										Where an individual comes out of it is found by itself, once it has let out
										enough. Choose a camera to mark it yourself.
									{/if}
								</p>
								{#if found.length}
									<p class="text-sm text-muted-foreground">
										Found by itself on {found.map((camera) => camera.label).join(', ')}
									</p>
								{/if}
								{#if ignored.length}
									<p class="text-sm text-muted-foreground">
										Off on {ignored.map((camera) => camera.label).join(', ')}
									</p>
								{/if}
								{#each cameras as camera (camera.id)}
									{@const counted = place.finding[camera.id]}
									{#if counted}
										<p class="text-sm text-muted-foreground">
											Looking on {camera.label}: {plural(counted, ['# let-out', '# let-outs'])} so far.
										</p>
									{/if}
								{/each}
								<!-- Far fewer names than individuals says the place is marked at the wrong spot. -->
								{#each [...marked, ...found] as camera (camera.id)}
									{@const tally = place.named[camera.id]}
									{#if tally?.left}
										<p class="text-sm text-muted-foreground">
											Named on {camera.label}: {tally.named} of the last {tally.left} that left.
										</p>
										{#if tally.left >= 10 && tally.named / tally.left < 0.3}
											<p
												class="flex flex-wrap items-center gap-x-2 gap-y-1 text-sm text-danger-foreground"
											>
												<span>
													Few names on {camera.label}. The camera or exit point may have moved.
												</span>
												<Button
													variant="outline"
													size="sm"
													disabled={pending}
													onclick={() =>
														change(() =>
															savePlace({ camera: camera.id, place: place.name, exit: null })
														)}
												>
													Find again
												</Button>
												<Button
													variant="outline"
													size="sm"
													disabled={pending}
													onclick={() =>
														change(() =>
															savePlace({ camera: camera.id, place: place.name, exit: false })
														)}
												>
													Not on this camera
												</Button>
											</p>
										{/if}
									{/if}
								{/each}
								<!-- What the place last said, so a person sees that it speaks. -->
								{#if place.kind && !place.connected}
									<p class="text-sm text-danger-foreground">Agrigate does not hear from it now.</p>
								{:else if place.last}
									<p class="text-sm text-muted-foreground">
										Last identified {place.last.name}, {recentMoment(place.last.at)}
									</p>
								{:else if place.kind}
									<p class="text-sm text-muted-foreground">Has identified nobody yet.</p>
								{/if}
							</div>
							<div class="flex flex-wrap gap-2">
								{#each cameras as camera (camera.id)}
									<Button
										variant={marked.includes(camera) || found.includes(camera)
											? 'secondary'
											: 'outline'}
										size="sm"
										disabled={pending}
										onclick={() => (marking = { place, camera })}
									>
										<SquareDashed data-icon="inline-start" aria-hidden="true" />
										{camera.label}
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
		{#if error}
			<p role="alert" class="text-sm text-danger-foreground">{error}</p>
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
			{@const { place, camera } = marking}
			<PlaceExit
				{camera}
				{place}
				ignored={!!place.ignored[camera.id]}
				markedElsewhere={cameras
					.filter(
						(other) => other.id !== camera.id && (place.exits[other.id] ?? place.areas[other.id])
					)
					.map((other) => other.label)}
				saving={pending}
				onDone={(exit) => change(() => savePlace({ camera: camera.id, place: place.name, exit }))}
			/>
		{/if}
	</Dialog.Content>
</Dialog.Root>
