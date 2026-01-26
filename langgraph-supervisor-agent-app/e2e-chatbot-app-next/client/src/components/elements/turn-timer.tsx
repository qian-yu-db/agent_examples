import { cn } from '@/lib/utils';
import { ClockIcon } from 'lucide-react';
import { memo } from 'react';

type TurnTimerBadgeProps = {
  duration: number;
  isRunning: boolean;
  className?: string;
};

/**
 * Formats duration in seconds to a human-readable string.
 * Examples: "5s", "1m 30s", "2m"
 */
const formatDuration = (seconds: number): string => {
  if (seconds < 60) {
    return `${seconds}s`;
  }
  const minutes = Math.floor(seconds / 60);
  const remainingSeconds = seconds % 60;
  if (remainingSeconds === 0) {
    return `${minutes}m`;
  }
  return `${minutes}m ${remainingSeconds}s`;
};

/**
 * Displays elapsed time for an assistant turn with a clock icon.
 * Shows pulse animation while running.
 */
export const TurnTimerBadge = memo(
  ({ duration, isRunning, className }: TurnTimerBadgeProps) => {
    // Only hide if never ran (duration stayed 0)
    // Show badge after completion to display final elapsed time
    if (duration === 0) {
      return null;
    }

    return (
      <div
        className={cn(
          'flex items-center gap-1 text-muted-foreground text-xs',
          className,
        )}
      >
        <ClockIcon
          className={cn('size-3', isRunning && 'animate-pulse text-blue-500')}
        />
        <span className={cn(isRunning && 'animate-pulse')}>
          {formatDuration(duration)}
        </span>
      </div>
    );
  },
);

TurnTimerBadge.displayName = 'TurnTimerBadge';
