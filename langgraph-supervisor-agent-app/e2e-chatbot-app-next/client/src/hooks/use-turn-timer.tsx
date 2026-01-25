import { useEffect, useRef, useState } from 'react';

const MS_IN_S = 1000;
const TICK_INTERVAL = 1000;

export type TurnTimerState = {
  duration: number;
  isRunning: boolean;
  startTime: number | null;
};

/**
 * Hook to track elapsed time for an assistant turn.
 * Starts timing when isStreaming becomes true, updates every second,
 * and stops when streaming ends.
 */
export const useTurnTimer = (isStreaming: boolean): TurnTimerState => {
  const [duration, setDuration] = useState(0);
  const [startTime, setStartTime] = useState<number | null>(null);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // Start timer when streaming begins
  useEffect(() => {
    if (isStreaming && startTime === null) {
      const now = Date.now();
      setStartTime(now);
      setDuration(0);
    }
  }, [isStreaming, startTime]);

  // Update duration every second while streaming
  useEffect(() => {
    if (isStreaming && startTime !== null) {
      // Update immediately
      setDuration(Math.round((Date.now() - startTime) / MS_IN_S));

      // Set up interval for updates
      intervalRef.current = setInterval(() => {
        setDuration(Math.round((Date.now() - startTime) / MS_IN_S));
      }, TICK_INTERVAL);

      return () => {
        if (intervalRef.current) {
          clearInterval(intervalRef.current);
          intervalRef.current = null;
        }
      };
    }
  }, [isStreaming, startTime]);

  // Finalize duration when streaming ends
  useEffect(() => {
    if (!isStreaming && startTime !== null) {
      // Clear any running interval
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
      // Calculate final duration
      setDuration(Math.round((Date.now() - startTime) / MS_IN_S));
      setStartTime(null);
    }
  }, [isStreaming, startTime]);

  return {
    duration,
    isRunning: isStreaming && startTime !== null,
    startTime,
  };
};
