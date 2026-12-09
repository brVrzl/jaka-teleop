#define _GNU_SOURCE
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <stdio.h>

/* Process-local experiment. Only the exact observed SDK request is changed. */
ssize_t sendmsg(int fd, const struct msghdr *msg, int flags) {
    typedef ssize_t (*send_fn)(int,const struct msghdr*,int);
    send_fn original = (send_fn)dlsym(RTLD_NEXT,"sendmsg");
    if (!original) { errno=ENOSYS; return -1; }
    if (!msg || msg->msg_iovlen != 1 || msg->msg_name || msg->msg_control)
        return original(fd,msg,flags);
    const char *ip=getenv("JAKA_EDG_COMPAT_IP");
    if (!ip) return original(fd,msg,flags);
    struct sockaddr_in peer; socklen_t size=sizeof(peer);
    if (getpeername(fd,(struct sockaddr*)&peer,&size) || peer.sin_family!=AF_INET ||
        peer.sin_port!=htons(10001) || peer.sin_addr.s_addr!=inet_addr(ip))
        return original(fd,msg,flags);
    const char *request=msg->msg_iov[0].iov_base;
    size_t length=msg->msg_iov[0].iov_len;
    const char *client=getenv("JAKA_EDG_COMPAT_CLIENT_IP");
    if (!client) return original(fd,msg,flags);
    char expected[256];
    int matched=0;
    const int ports[2]={10010,-999};
    for (int index=0;index<2;++index) {
        int n=snprintf(expected,sizeof(expected),"{\"cmdName\":\"set_edg_stat_port\",\"ip\":\"%s\",\"port\":%d}",client,ports[index]);
        if (n>=0 && (size_t)n<sizeof(expected) && (size_t)n==length && !memcmp(request,expected,length)) matched=1;
    }
    if (!matched) return original(fd,msg,flags);
    const char field[]="\"mode\":0,";
    size_t extra=sizeof(field)-1;
    char *patched=malloc(length+extra);
    if (!patched) { errno=ENOMEM; return -1; }
    patched[0]='{';
    memcpy(patched+1,field,extra);
    memcpy(patched+1+extra,request+1,length-1);
    struct iovec iov={patched,length+extra};
    struct msghdr copy=*msg; copy.msg_iov=&iov;
    ssize_t result=original(fd,&copy,flags);
    int saved=errno; free(patched);
    if (result==(ssize_t)(length+extra)) return (ssize_t)length;
    if (result>=0) { errno=EIO; return -1; }
    errno=saved; return result;
}
