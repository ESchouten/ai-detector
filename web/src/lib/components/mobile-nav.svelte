<script lang="ts">
	import { page } from '$app/state';
	import { isActive, type NavItem } from '#lib/navigation.ts';
	let { items }: { items: NavItem[] } = $props();
</script>

<nav
	aria-label="Main"
	class="fixed inset-x-0 bottom-0 z-30 border-t bg-background/95 pb-[env(safe-area-inset-bottom)] backdrop-blur md:hidden"
>
	<!-- Each tab is as wide as its word needs, and they share what is left. -->
	<ul class="mx-auto flex max-w-lg">
		{#each items as item (item.href)}
			{const active = $derived(isActive(item, page.url.pathname))}
			<li class="flex-auto">
				<a
					href={item.href}
					aria-current={active ? 'page' : undefined}
					class="flex h-16 flex-col items-center justify-center gap-1 text-[0.6875rem] font-medium text-muted-foreground outline-none focus-visible:bg-accent aria-[current=page]:text-primary"
				>
					<item.icon class="size-[1.375rem]" aria-hidden="true" />
					{item.title}
				</a>
			</li>
		{/each}
	</ul>
</nav>
