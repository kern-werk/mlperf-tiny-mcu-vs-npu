#undef __errno
int *__errno(void) { static int e; return &e; }
