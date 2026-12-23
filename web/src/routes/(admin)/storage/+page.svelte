<script lang="ts">
	import { toast } from 'svelte-sonner';
	import { resolve } from '$app/paths';
	import { Button } from '#lib/components/ui/button/index.ts';
	import { Input } from '#lib/components/ui/input/index.ts';
	import { Progress } from '#lib/components/ui/progress/index.ts';
	import * as Field from '#lib/components/ui/field/index.ts';
	import * as Alert from '#lib/components/ui/alert/index.ts';
	import ConfirmRemove from '#lib/components/confirm-remove.svelte';
	import PageHeader from '#lib/components/page-header.svelte';
	import { calendarDate, calendarDay, dataSize, plural } from '#lib/format.ts';
	import { Attempt } from '#lib/hooks/attempt.svelte.ts';
	import { errorMessage, refresh } from '#lib/remote-calls.ts';
	import { getIdentityStorage } from '#lib/remote/identities.remote.ts';
	import {
		clearCache,
		getDiskSpace,
		getRecordingsBefore,
		removeRecordingsBefore
	} from '#lib/remote/storage.remote.ts';

	const space = $derived(await getDiskSpace());
	const used = $derived(space.total - space.available);
	const identityStorage = getIdentityStorage();
	let before = $state('');
	const old = $derived(before ? getRecordingsBefore(before) : undefined);
	const removing = new Attempt();
	const clearing = new Attempt();

	async function remove(revision: string) {
		await removing.run(async () => {
			const count = await removeRecordingsBefore({ before, revision });
			toast.success(plural(count, ['Removed # recording.', 'Removed # recordings.']));
		}, 'Recordings could not be removed.');
		await refresh(getDiskSpace(), getRecordingsBefore(before));
	}
	const clear = () =>
		clearing.run(async () => {
			await clearCache();
			toast.success(
				'Prepared models and unused model downloads removed. Current source models were kept.'
			);
			await refresh(getDiskSpace());
		}, 'The cache could not be cleared.');
</script>

<section class="page-narrow">
	<PageHeader
		back={{ href: resolve('settings'), label: 'Settings' }}
		title="Storage"
		description="Recordings are kept until you remove them. Nothing is deleted automatically."
	/>

	<div class="panel flex flex-col gap-3 p-5">
		<div class="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
			<p class="text-lg font-semibold tabular-nums">{dataSize(space.available)} free</p>
			<p class="text-sm text-muted-foreground tabular-nums">
				{dataSize(used)} used of {dataSize(space.total)}
			</p>
		</div>
		<Progress
			value={space.total ? (100 * used) / space.total : 0}
			aria-label="Storage used"
			class={space.low ? '[&>div]:bg-status-bad' : ''}
		/>
	</div>
	{#if space.low}
		<Alert.Root variant="destructive">
			<Alert.Title>Storage is almost full</Alert.Title>
			<Alert.Description>Free some space so new recordings can be saved.</Alert.Description>
		</Alert.Root>
	{/if}

	<section class="flex flex-col gap-4" aria-labelledby="storage-cleanup">
		<div class="flex flex-col gap-1">
			<h2 id="storage-cleanup" class="text-base font-semibold">Remove old recordings</h2>
			<p class="text-sm text-muted-foreground">
				Choose a date to see how many recordings would be removed. Export the ones you want to keep
				first from
				<a
					href={resolve('detections')}
					class="font-medium text-foreground underline underline-offset-4"
				>
					Recordings
				</a>.
			</p>
		</div>
		<Field.Field class="w-fit">
			<Field.Label for="before-date">Recordings before</Field.Label>
			<Input
				id="before-date"
				type="date"
				max={calendarDay(new Date())}
				bind:value={before}
				oninput={() => (removing.error = '')}
				disabled={removing.pending}
			/>
		</Field.Field>
		{#if removing.error || old?.error}
			<p role="alert" class="text-sm text-danger-foreground">
				{removing.error || errorMessage(old?.error, 'Could not read the recordings.')}
			</p>
		{/if}
		{#if old?.current}
			{const { count, revision } = $derived(old.current)}
			<p role="status" class="text-sm font-medium">
				{plural(count, [
					`# recording before ${calendarDate(before)}`,
					`# recordings before ${calendarDate(before)}`
				])}
			</p>
			{#if count}
				<ConfirmRemove
					trigger="Remove these recordings…"
					title={plural(count, ['Remove # recording?', 'Remove # recordings?'])}
					description="Removing them cannot be undone. Settings and newer recordings are kept."
					keep="Keep recordings"
					confirm="Remove"
					disabled={removing.pending}
					onConfirm={() => remove(revision)}
				/>
			{/if}
		{/if}
	</section>

	<section class="flex flex-col gap-4 border-t pt-6" aria-labelledby="storage-cache">
		<div class="flex flex-col gap-1">
			<h2 id="storage-cache" class="text-base font-semibold">Model cache</h2>
			<p class="text-sm text-muted-foreground">
				Prepared models and unused downloads. Pause monitoring before clearing them; the next start
				prepares models again, which can take several minutes on NVIDIA hardware.
			</p>
		</div>
		<Button variant="outline" class="self-start" disabled={clearing.pending} onclick={clear}>
			Clear model cache
		</Button>
		{#if clearing.error}
			<p role="alert" class="text-sm text-danger-foreground">{clearing.error}</p>
		{/if}
	</section>

	{#if identityStorage.error}
		<!-- Leave core disk space and cleanup controls usable if identity sizing fails. -->
	{:else if !identityStorage.ready}
		<p class="border-t pt-6 text-sm text-muted-foreground">Checking identity storage…</p>
	{:else}
		{const usage = $derived(identityStorage.current)}
		{#if usage}
			<section class="flex flex-col gap-2 border-t pt-6" aria-labelledby="storage-identities">
				<h2 id="storage-identities" class="text-base font-semibold">Identities</h2>
				<p class="flex flex-wrap gap-x-1.5 text-sm tabular-nums">
					<span class="font-medium">{dataSize(usage.bytes)}</span>
					<span aria-hidden="true" class="text-muted-foreground">·</span>
					<span class="text-muted-foreground">
						{plural(usage.named, ['# named sighting', '# named sightings'])}
					</span>
					{#if usage.other}
						<span aria-hidden="true" class="text-muted-foreground">·</span>
						<span class="text-muted-foreground">
							{plural(usage.other, ['# unnamed', '# unnamed'])}
						</span>
					{/if}
				</p>
				<p class="text-sm text-muted-foreground">
					Named sightings stay until you delete them on
					<a
						href={resolve('identities')}
						class="font-medium text-foreground underline underline-offset-4"
					>
						Identities
					</a>. Unnamed ones are kept only while live or used by a saved recording.
				</p>
			</section>
		{/if}
	{/if}
</section>
