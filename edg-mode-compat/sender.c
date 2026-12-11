#include <sys/socket.h>
#include <arpa/inet.h>
#include <string.h>
#include <unistd.h>
int main(int argc,char**argv){if(argc!=2)return 2;int fd=socket(AF_INET,SOCK_STREAM,0);struct sockaddr_in a={0};a.sin_family=AF_INET;a.sin_port=htons(10001);inet_pton(AF_INET,"127.0.0.1",&a.sin_addr);if(connect(fd,(void*)&a,sizeof(a)))return 3;struct iovec i={argv[1],strlen(argv[1])};struct msghdr m={0};m.msg_iov=&i;m.msg_iovlen=1;long n=sendmsg(fd,&m,0);close(fd);return n==(long)strlen(argv[1])?0:4;}