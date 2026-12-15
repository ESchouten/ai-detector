<script lang="ts">
	import { onMount } from 'svelte';
	import * as Field from '$lib/components/ui/field';
	import { Input } from '$lib/components/ui/input';
	import { Switch } from '$lib/components/ui/switch';
	import SightingPicture from '$lib/components/sighting-picture.svelte';
	import { plural, recentMoment } from '$lib/format';
	import { errorMessage } from '$lib/remote-calls';
	import { getReaders, saveReaderCameras } from '$lib/remote/identities.remote';

	// A reader reads the number an individual carries, such as on her ear tag, on the cameras that
	// follow the individuals. With Agrigate a read is an animal of the herd and gets her number, so
	// a tag and a robot never give one cow two names; without it the number read is her name.
	const panel = $derived(await getReaders());
	let saving = $state<string | null>(null);
	let error = $state('');
	let search = $state('');
	const REFRESH = 15_000;
	onMount(() => {
		const timer = setInterval(() => {
			if (saving || document.hidden) return;
			void getReaders()
				.refresh()
				.catch(() => undefined);
		}, REFRESH);
		return () => clearInterval(timer);
	});
	const reading = $derived(panel?.cameras.filter((camera) => camera.reading) ?? []);
	const read = $derived(panel?.names.filter((name) => name.count) ?? []);
	const listed = $derived.by(() => {
		const query = search.trim().toLowerCase();
		const names = panel?.names ?? [];
		if (!query) return names;
		return names.filter(
			(item) => item.name.toLowerCase().includes(query) || item.tag?.toLowerCase().includes(query)
		);
	});

	async function choose(camera: string, on: boolean) {
		if (!panel) return;
		saving = camera;
		error = '';
		try {
			const chosen = panel.cameras
				.filter((item) => (item.id === camera ? on : item.reading))
				.map((item) => item.id);
			await saveReaderCameras(chosen);
			await getReaders().refresh();
		} catch (cause) {
			error = errorMessage(cause, 'Try again.');
		} finally {
			saving = null;
		}
	}
</script>

{#if panel}
	<section class="flex flex-col gap-3" aria-labelledby="identities-tags">
		<div class="flex flex-col gap-1">
			<h2 id="identities-tags" class="text-base font-semibold">Ear tags</h2>
			<p class="text-sm text-muted-foreground">
				{#if panel.herd}
					The number on an ear tag is looked up in the herd, and the cow gets her number there, the
					same as at the robot.
				{:else}
					The number on an ear tag becomes the cow’s name.
				{/if}
			</p>
		</div>

		<Field.Group class="panel gap-4 p-4">
			<Field.Legend variant="label">Read ear tags on</Field.Legend>
			{#each panel.cameras as camera (camera.id)}
				<Field.Field orientation="horizontal" data-disabled={saving !== null}>
					<Field.Content>
						<Field.Label for={`tags-${camera.id}`}>{camera.label}</Field.Label>
					</Field.Content>
					<Switch
						id={`tags-${camera.id}`}
						checked={camera.reading}
						onCheckedChange={(on) => choose(camera.id, on)}
						disabled={saving !== null}
					/>
				</Field.Field>
			{/each}
			{#if !reading.length}
				<p class="text-sm text-muted-foreground">Ear tags are not read on any camera.</p>
			{/if}
			{#if error}
				<p role="alert" class="text-sm text-danger-foreground">{error}</p>
			{/if}
		</Field.Group>

		{#if panel.problem}
			<p role="alert" class="text-sm text-danger-foreground">
				{#if panel.problem === 'token'}
					Agrigate refuses the token, so the herd is not known and no ear tag names a cow.
				{:else}
					Agrigate does not answer, so the herd is not known and no ear tag names a cow.
				{/if}
			</p>
		{/if}

		{#if panel.names.length}
			<p class="text-sm text-muted-foreground">
				{#if panel.herd}
					{plural(read.length, ['# cow of the herd read', '# cows of the herd read'])},
					{plural(panel.names.length - read.length, ['# not yet', '# not yet'])}.
				{:else}
					{plural(read.length, ['# ear tag read', '# ear tags read'])}.
				{/if}
			</p>
			{#if panel.names.length >= 6}
				<Input
					type="search"
					bind:value={search}
					placeholder="Find by number or ear tag"
					aria-label="Find by number or ear tag"
				/>
			{/if}
			<ul class="panel divide-y">
				{#each listed as item (item.name)}
					<li class="flex items-center gap-3 px-4 py-2.5">
						<div class="relative size-12 shrink-0 overflow-hidden rounded-md bg-media">
							{#if item.latest}
								<SightingPicture sighting={item.latest} loading="lazy" />
							{/if}
						</div>
						<div class="flex min-w-0 flex-1 flex-col">
							<span class="text-sm font-medium">
								{item.name}
								{#if item.tag && item.tag !== item.name}
									<span class="font-normal text-muted-foreground">· {item.tag}</span>
								{/if}
							</span>
							<span class="text-xs text-muted-foreground">
								{#if item.latest}
									{plural(item.count, ['Read on # sighting', 'Read on # sightings'])}, last {recentMoment(
										item.latest.seen
									)}
								{:else}
									Not read yet
								{/if}
							</span>
						</div>
					</li>
				{/each}
			</ul>
		{:else if !panel.problem}
			<p class="text-sm text-muted-foreground">No ear tag has been read yet.</p>
		{/if}
	</section>
{/if}
